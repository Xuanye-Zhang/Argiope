"""Client training, evaluation and aggregator/protocol construction.

``scripts/run_cifar10.py`` drives these functions round by round (see
``utils/argiope_runtime.py``); this module has no command-line entry point.
"""

from contextlib import contextmanager
import logging
import math
from unittest.mock import patch

import torch
from tqdm import tqdm

from helper import Helper
from aggregation.factory import build_aggregation
from argiope.execution import ArgiopeTreeProtocol
from attacks.aggregator import PerturbOutput, ReplaceOutput, SkipDefense
from protocol.centralized import CentralizedProtocol
from protocol.byzantine_no_verify import ByzantineNoVerifyProtocol
from protocol.full_verify import FullVerifyProtocol

logger = logging.getLogger('logger')


def train(hlpr: Helper, epoch, model, optimizer, train_loader, attack=True):
    """One local epoch; malicious clients (``attack=True``) add the backdoor loss."""
    criterion = hlpr.task.criterion
    model.train()
    loss_total, loss_count = 0.0, 0

    for i, data in tqdm(enumerate(train_loader),
                        disable=not getattr(hlpr.params, 'progress', False)):
        batch = hlpr.task.get_batch(i, data)
        model.zero_grad()
        loss = hlpr.attack.compute_blind_loss(model, criterion, batch, attack)
        value = loss.item()  # Python float; never keep the graph alive across batches.
        if not math.isfinite(value):
            raise FloatingPointError(f'Nonfinite client training loss at local epoch {epoch}, batch {i}')
        loss_total += value
        loss_count += 1
        loss.backward()
        optimizer.step()

        hlpr.report_training_losses_scales(i, epoch)
        if i == hlpr.params.max_batch_id:
            break

    return {'training_loss_sum': loss_total, 'training_batches': loss_count}


def test(hlpr: Helper, epoch, backdoor=False):
    """Clean accuracy, or with ``backdoor=True`` the share of triggered test images
    classified as the target label (ASR, including images of the target class)."""
    model = hlpr.task.model
    model.eval()
    hlpr.task.reset_metrics()

    with torch.no_grad():
        for i, data in tqdm(
                enumerate(hlpr.task.test_loader),
                disable=not getattr(hlpr.params, 'progress', False)):
            batch = hlpr.task.get_batch(i, data)
            if backdoor:
                batch = hlpr.attack.synthesizer.make_backdoor_batch(batch,
                                                                    test=True,
                                                                    attack=True)

            outputs = model(batch.inputs)
            hlpr.task.accumulate_metrics(outputs=outputs, labels=batch.labels)
    metric = hlpr.task.report_metrics(epoch,
                             prefix=f'Backdoor {str(backdoor):5s}. Epoch: ',
                             tb_writer=hlpr.tb_writer,
                             tb_prefix=f'Test_backdoor_{str(backdoor):5s}')

    return metric


def _distance_function_context(pairwise_function):
    """Temporarily route Krum/NNM distance work to an explicit device."""

    @contextmanager
    def scoped():
        with patch('aggregation.krum.pairwise_squared_l2', pairwise_function), \
                patch('aggregation.nnm.pairwise_squared_l2', pairwise_function):
            yield
    return scoped()


def make_aggregation_function(hlpr):
    """Build the configured aggregator while keeping protocol execution fixed."""
    p = hlpr.params
    return build_aggregation(p.aggregation, num_byzantine=p.aggregation_num_byzantine,
                             server_lr=p.fl_eta, normalization_denominator=p.num_clients_total,
                             multi_krum_m=p.aggregation_multi_krum_m,
                             nnm_base_aggregation=p.nnm_base_aggregation)


def make_aggregator_adversary(hlpr):
    name = getattr(hlpr.params, 'aggregator_attack', 'none').lower()
    if name in ('none', ''):
        return None
    if name == 'skip_defense':
        # Internal-node FedAvg averages that node's children, not the entire
        # registered FL population. Existing flat-protocol semantics stay intact.
        denominator = (None if hlpr.params.protocol == 'argiope_tree'
                       else hlpr.params.num_clients_total)
        return SkipDefense(
            fallback=hlpr.params.aggregator_attack_fallback,
            normalization_denominator=denominator,
            server_lr=(1.0 if hlpr.params.protocol == 'argiope_tree' else hlpr.params.fl_eta))
    if name == 'replace_output':
        source = hlpr.params.aggregator_attack_source_client
        if source is None:
            raise ValueError('aggregator_attack_source_client is required')
        return ReplaceOutput(source_client_id=source)
    if name == 'perturb_output':
        return PerturbOutput(
            scale=hlpr.params.aggregator_attack_scale,
            source_client_id=hlpr.params.aggregator_attack_source_client)
    raise ValueError(f'Unknown aggregator attack: {name}')


def make_protocol(hlpr):
    name = getattr(hlpr.params, 'protocol', 'centralized').lower()
    if name in ('centralized', 'honest_centralized'):
        return CentralizedProtocol()
    adversary = make_aggregator_adversary(hlpr)
    if name == 'argiope_tree':
        p = hlpr.params
        return ArgiopeTreeProtocol(fanouts=p.argiope_fanouts, tree_seed=p.argiope_tree_seed,
                                   randomize=p.argiope_randomize,
                                   local_byzantine=p.argiope_local_byzantine,
                                   local_f_policy=p.argiope_local_f_policy,
                                   tree_refresh=p.argiope_tree_refresh,
                                   adversary=adversary, attack_nodes=p.argiope_attack_nodes)
    if name in ('byzantine_no_verify', 'unverified'):
        return ByzantineNoVerifyProtocol(adversary=adversary)
    if name == 'full_verify':
        if hlpr.params.num_validators is None:
            raise ValueError('num_validators is required for full_verify')
        return FullVerifyProtocol(
            num_validators=hlpr.params.num_validators,
            adversary=adversary,
            execute_all_validators=hlpr.params.full_verify_execute_all_validators)
    raise ValueError(f'Unknown aggregation protocol: {name}')


def train_selected_clients(hlpr, round_id, participants):
    """Train selected clients and return detached deltas without aggregating."""
    global_model = hlpr.task.model
    local_model = hlpr.task.local_model
    updates = []

    for user in tqdm(participants,
                     disable=not getattr(hlpr.params, 'progress', False)):
        hlpr.task.copy_params(global_model, local_model)
        optimizer = hlpr.task.make_optimizer(local_model)
        training_stats = {'training_loss_sum': 0.0, 'training_batches': 0}
        for local_epoch in range(hlpr.params.fl_local_epochs):
            try:
                if user.compromised:
                    stats = train(hlpr, local_epoch, local_model, optimizer,
                          user.train_loader, attack=True)
                else:
                    stats = train(hlpr, local_epoch, local_model, optimizer,
                          user.train_loader, attack=False)
            except Exception:
                logger.exception('Client training failed: FL round=%s client=%s local_epoch=%s',
                                 round_id, user.user_id, local_epoch)
                raise
            for key in training_stats:
                training_stats[key] += stats[key]
        num_samples = len(user.train_loader.sampler)
        local_update = hlpr.task.get_model_update(
            local_model, global_model, participant_id=user.user_id,
            round_id=round_id, num_samples=num_samples)
        if user.compromised:
            # The existing client attack scales a delta in-place.  It remains
            # wholly in the client-attack path, before aggregation.
            hlpr.attack.fl_scale_update(local_update.state_dict)
        local_update.metadata['malicious_leaf'] = bool(user.compromised)
        local_update.metadata.update(training_stats)
        updates.append(hlpr.task.clip_model_update(local_update))
    return updates

