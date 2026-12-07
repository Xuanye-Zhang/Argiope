"""Parallel client training in spawned worker processes.

Each participant trains with its own seed derived from (training seed, round,
client), so results do not depend on the number of workers or on scheduling.
"""
import hashlib
import math
import multiprocessing as mp
import os
from unittest.mock import patch

import torch

from argiope.seeding import seed_client
from core.model_update import ModelUpdate
from helper import Helper
from tasks.fl.fl_user import FLUser
from utils.argiope_runtime import initialized_identity
from utils.argiope_resilience import population
import training

DEFAULT_WORKERS = 15
WORKER_CPU_THREADS = 2
SEED_POLICY = 'sha256(argiope-parallel-v1:master-seed:round:client), first 32 bits'
_HELPER = _SHARED = _COUNTS = _TRAINING_SEED = None


def client_seed(master, round_id, client_id):
    key = f'argiope-parallel-v1:{master}:{round_id}:{client_id}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'big')


def _initialize(config, shared, expected_identity, ready, training_seed):
    global _HELPER, _SHARED, _COUNTS, _TRAINING_SEED
    try:
        torch.set_num_threads(WORKER_CPU_THREADS)
        torch.set_num_interop_threads(1)
        assert config.get('loss_threshold') is None and not config.get('backdoor_dynamic_position')
        assert not config.get('dp') and not config.get('fl_diff_privacy')
        def folders(self):
            self.params.folder_path = os.devnull
            self.tb_writer = None
        with patch.object(Helper, 'make_folders', folders):
            helper = Helper(config)
        actual = initialized_identity(helper, population(config['num_clients_total'], 100))
        if actual != expected_identity:
            raise ValueError('parallel worker initialization differs from coordinator')
        for module in helper.task.local_model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.momentum is None:
                raise ValueError('parallel mode requires fixed BatchNorm momentum')
        _COUNTS = {'loss': 0.0, 'batches': 0}
        original = helper.attack.compute_blind_loss
        def observed(*args, **kwargs):
            loss = original(*args, **kwargs)
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError('nonfinite client training loss')
            _COUNTS['loss'] += value
            _COUNTS['batches'] += 1
            return loss
        helper.attack.compute_blind_loss = observed
        _HELPER, _SHARED, _TRAINING_SEED = helper, shared, training_seed
        ready.put(('ready', os.getpid()))
    except BaseException as error:
        ready.put(('error', repr(error)))
        raise


def _train(item):
    epoch, client_id, compromised = item
    helper = _HELPER
    helper.task.model.load_state_dict(_SHARED, strict=True)
    seed = client_seed(_TRAINING_SEED, epoch, client_id)
    seed_client(seed)
    _COUNTS.update(loss=0.0, batches=0)
    user = FLUser(client_id, compromised=compromised,
                  train_loader=helper.task.fl_train_loaders[client_id])
    original = helper.task.get_model_update
    def host_update(*args, **kwargs):
        result = original(*args, **kwargs)
        return result if next(iter(result.state_dict.values())).device.type == 'cpu' else result.to('cpu')
    with patch.object(helper.task, 'get_model_update', host_update):
        update = training.train_selected_clients(helper, epoch, [user])[0]
    items = list(update.state_dict.items())
    if not items or any(t.dtype != torch.float32 for _, t in items):
        raise ValueError('parallel IPC expects float32 update tensors')
    specs = [(k, tuple(v.shape), v.numel()) for k, v in items]
    # IPC payload is one [d] vector; specs retain each named tensor's shape.
    flat = torch.cat([v.reshape(-1) for _, v in items])
    return (update.participant_id, update.round_id, update.num_samples, update.metadata,
            specs, flat, dict(_COUNTS))


class ParallelClients:
    def __init__(self, config, helper, identity, training_seed, workers=DEFAULT_WORKERS):
        if type(workers) is not int or workers < 1:
            raise ValueError('the number of client worker processes must be a positive integer')
        self.workers = workers
        self.shared = {k: v.detach().cpu().clone().share_memory_()
                       for k, v in helper.task.model.state_dict().items()}
        ctx = mp.get_context('spawn')
        self.ready = ctx.Queue()
        self.pool = ctx.Pool(workers, initializer=_initialize,
                             initargs=(config, self.shared, identity, self.ready, training_seed))
        try:
            pids = set()
            for _ in range(workers):
                kind, value = self.ready.get(timeout=300)
                if kind != 'ready': raise RuntimeError('parallel worker initialization failed: ' + value)
                pids.add(value)
            if len(pids) != workers: raise RuntimeError('parallel worker initialization duplicated')
        except BaseException:
            self.close(force=True)
            raise

    def train(self, helper, epoch, participants):
        for k, value in helper.task.model.state_dict().items():
            self.shared[k].copy_(value.detach().cpu())
        tasks = [(epoch, u.user_id, u.compromised) for u in participants]
        results, counts = [], {'loss': 0.0, 'batches': 0}
        # chunksize=1 keeps the participant order while clients train concurrently.
        for cid, rid, samples, metadata, specs, flat, stat in self.pool.imap(_train, tasks, chunksize=1):
            offset, state = 0, {}
            for name, shape, size in specs:
                # Reconstruct each model-delta tensor from its slice of [d].
                state[name] = flat[offset:offset+size].view(shape)
                offset += size
            if offset != flat.numel(): raise ValueError('parallel update IPC size mismatch')
            results.append(ModelUpdate(cid, rid, state, samples, metadata))
            counts['loss'] += stat['loss']; counts['batches'] += stat['batches']
        return results, counts

    def close(self, force=False):
        if getattr(self, 'pool', None) is not None:
            if force:
                self.pool.terminate()
            else:
                self.pool.close()
            self.pool.join(); self.pool = None
        if getattr(self, 'ready', None) is not None:
            self.ready.close(); self.ready.join_thread(); self.ready = None
