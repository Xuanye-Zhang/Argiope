"""Isolated, no-checkpoint worker for Argiope experiment records."""

from contextlib import contextmanager, nullcontext
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import platform
import shutil
import time
import traceback
from unittest.mock import patch

from utils.argiope_paper_matrix import (ROOT, atomic_bytes, digest,
    population, require, resources, available_resources, write_json)


def seeded_placement(n, topology, round_id, master_seed):
    from argiope.seeds import effective_tree_seed
    from argiope.tree import build_tree
    seed = effective_tree_seed(master_seed, round_id, 'per_round')
    tree = build_tree([f'leaf:{i}' for i in range(n)], topology, seed=seed, randomize=True)
    leaves = [int(k.split(':')[1]) for node in tree.levels[0] for k in node.child_ids]
    require(len(leaves) == len(set(leaves)) == n and set(leaves) == set(range(n)), 'invalid leaf placement')
    return dict(round=round_id, effective_seed=seed, leaf_permutation=leaves, topology_digest=digest(tree.to_dict()))


@contextmanager
def exclusive_lock(path):
    """Kernel lock releases on process death; an old filename is not a stale lock."""
    try:
        import fcntl
    except ImportError:  # Windows has no POSIX advisory locks; runs use fresh output dirs anyway.
        fcntl = None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        if fcntl is not None:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f'Another process is already writing to {path.parent}') from error
        stream.seek(0)
        stream.truncate()
        stream.write(json.dumps(dict(pid=os.getpid())) + '\n')
        stream.flush()
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(stream, fcntl.LOCK_UN)


def file_digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b''):
            value.update(block)
    return value.hexdigest()


def successful(job, output, source_signature, verify_hash=True):
    rounds = job['rounds']
    directory = Path(output) / 'jobs' / job['id']
    path = directory / 'completion.json'
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    require(result['source_signature'] == source_signature and result['config_digest'] == job['config_digest']
            and result['job_id'] == job['id'] and result['completed_rounds'] == rounds,
            f"incompatible completion marker: {job['id']}")
    rows = [json.loads(line) for line in (directory / 'round_metrics.jsonl').read_text().splitlines()]
    require([r['round_id'] for r in rows] == list(range(1, rounds + 1)), 'successful run has missing/duplicate rounds')
    require(result.get('checkpoint_policy') == 'disabled', 'unexpected checkpoint policy')
    if verify_hash:
        require(file_digest(directory / 'round_metrics.jsonl') == result['metrics_sha256'], 'committed metrics checksum mismatch')
    return True


def project_records(directory, rows, nodes, positions):
    """Atomically write the accumulated round, node and placement records."""
    for name, records in [('round_metrics.jsonl', rows), ('node_trace.jsonl', nodes),
                          ('participant_placement.jsonl', positions)]:
        atomic_bytes(Path(directory) / name, ''.join(json.dumps(r, allow_nan=False) + '\n' for r in records).encode())


def validate_result(job, result, round_id):
    """Apply the original method-specific result checks without recomputation."""
    if job["aggregation"] == "multi_krum":
        return validate_multikrum_result(job, result, round_id)
    return validate_standard_result(job, result, round_id)


def validate_standard_result(job, result, round_id):
    from utils.round_logging import normalize_work_metrics
    if job['aggregation'] == 'fedavg':
        md = result.metadata
        normalize_work_metrics(md)
        require(md['num_submitted_updates'] == job['N'], 'FedAvg submitted count mismatch')
        require(md['total_pairwise_distance_evaluations'] == 0, 'FedAvg must not compute distances')
        require(md['logical_work']['number_of_aggregation_invocations'] == 1, 'FedAvg invocation mismatch')
        output = result.update.metadata
        require(output['aggregation'] == 'fedavg' and output['normalization_denominator'] == job['N']
                and output['num_updates'] == job['N'] and output['server_lr'] == 1.0, 'FedAvg configuration mismatch')
        return [dict(round_id=round_id, node_id='flat', n=job['N'], f=0, reducer='fedavg')], None
    md = result.metadata
    normalize_work_metrics(md)
    expected = job['expected_work']
    for actual, key in [('total_pairwise_distance_evaluations', 'pairs'),
                        ('peak_node_pairwise_distance_evaluations', 'peak_pairs'),
                        ('critical_path_pairwise_distance_evaluations', 'critical_pairs')]:
        require(md[actual] == expected[key], f'wrong observed {actual}')
    work = md['logical_work']
    require(work['number_of_aggregation_invocations'] == expected['invocations'], 'wrong reducer invocation count')
    require(work.get('number_of_preprocessing_invocations', 0) == (expected['invocations'] if job['aggregation'] == 'nnm' else 0),
            'wrong NNM preprocessing invocation count')
    require(md['num_submitted_updates'] == job['N'], 'wrong submitted count')
    if job['topology']:
        planned = seeded_placement(job['N'], job['topology'], round_id, job['tree_master_seed'])
        require(digest(md['tree_topology']) == planned['topology_digest'], 'actual topology differs from matched schedule')
        require(md['local_f_per_level'] == job['local_f'] and md['per_level_node_count'] == expected['nodes_by_level'],
                'wrong local bounds or node counts')
        records = [(r['node_id'], r['fanout'], r['local_num_byzantine'], r['metadata']['output_metadata']) for r in md['tree_records']]
    else:
        planned = None
        records = [('flat', job['N'], job['f'], result.update.metadata)]
    nodes = []
    for node_id, n, f, output in records:
        if job['aggregation'] == 'nnm':
            require(output['base_aggregation'] == 'TrimmedMean' and output['num_byzantine'] == f
                    and output['base_metadata']['num_byzantine'] == f, 'NNM/TM local f mismatch')
            neighbors = output['neighbor_indices']
            require(len(neighbors) == n and all(len(a) == len(set(a)) == n-f and i in a for i, a in enumerate(neighbors)),
                    'wrong NNM nearest update set')
            node = dict(nnm_f=f, trimmed_mean_f=f, nnm_neighbor_count=n-f, trimmed_mean_remaining=n-2*f,
                        reducer='trimmed_mean')
        else:
            require(output['num_byzantine'] == f and output['neighbors_considered'] == n-f-2
                    and output['theory_bound_satisfied'], 'wrong standard Krum bounds')
            node = dict(krum_f=f, nearest_count=n-f-2)
        nodes.append(dict(round_id=round_id, node_id=node_id, n=n, f=f, **node))
    return nodes, planned


def validate_multikrum_result(job, result, round_id):
    from utils.round_logging import normalize_work_metrics
    md=result.metadata
    normalize_work_metrics(md)
    expected=job['expected_work']
    for actual,key in [('total_pairwise_distance_evaluations','pairs'),('peak_node_pairwise_distance_evaluations','peak_pairs'),('critical_path_pairwise_distance_evaluations','critical_pairs')]:
        require(md[actual]==expected[key],f'wrong observed {actual}')
    work=md['logical_work']
    require(md['num_submitted_updates']==job['N'],'wrong submitted count')
    require(work['number_of_aggregation_invocations']==expected['invocations'],'wrong reducer invocation count')
    require(work.get('number_of_preprocessing_invocations',0)==0,'unexpected preprocessing invocation')
    if job['topology']:
        planned=seeded_placement(job['N'],job['topology'],round_id,job['tree_master_seed'])
        require(digest(md['tree_topology'])==planned['topology_digest'],'actual topology differs from matched schedule')
        require(md['local_f_per_level']==job['local_f'] and md['per_level_node_count']==expected['nodes_by_level'],'wrong local bounds or node counts')
        records=[(r['node_id'],r['fanout'],r['local_num_byzantine'],r['metadata']['output_metadata']) for r in md['tree_records']]
    else:
        planned=None
        records=[('flat',job['N'],job['f'],result.update.metadata)]
    nodes=[]
    for node_id,n,f,output in records:
        require(output['aggregation']=='multi_krum' and output['num_updates']==n and output['num_byzantine']==f
            and output['m']==job['multi_krum_m'] and output['neighbors_considered']==n-f-2
            and len(output['selected_indices'])==job['multi_krum_m']
            and len(set(output['selected_indices']))==job['multi_krum_m'] and output['server_lr']==1.0,
            'wrong Multi-Krum execution or local bounds')
        nodes.append(dict(round_id=round_id,node_id=node_id,n=n,f=f,m=job['multi_krum_m'],nearest_count=n-f-2,reducer='multi_krum'))
    require(len(records)==expected['invocations'],'wrong number of Multi-Krum nodes')
    return nodes,planned


def runtime_environment(torch, policy):
    import numpy as np
    import torchvision
    return dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0) if policy['training_device'] == 'cuda' else None,
                visible_cuda_devices=torch.cuda.device_count(), cpu_threads=policy['cpu_threads'])


def initialized_identity(helper, pop):
    from core.model_update import ModelUpdate
    partitions = [list(map(int, loader.sampler.indices)) for loader in helper.task.fl_train_loaders]
    flattened = [i for ids in partitions for i in ids]
    require(len(flattened) == len(set(flattened)) == 50000 and set(flattened) == set(range(50000)), 'partition coverage')
    actual_partition = hashlib.sha256(json.dumps(partitions, separators=(',', ':')).encode()).hexdigest()
    require(actual_partition == pop['partition_digest'] and list(map(len, partitions)) == pop['participant_sample_counts'],
            'actual partition differs from population manifest')
    require(helper.task.adversaries == pop['malicious_client_ids'], 'actual malicious IDs differ from population manifest')
    require(type(helper.task.model).__module__ == 'models.resnet_cifar', 'expected CIFAR ResNet-18')
    data_digest = hashlib.sha256(helper.task.train_dataset.data.tobytes())
    data_digest.update(bytes(helper.task.train_dataset.targets))
    test_digest = hashlib.sha256(helper.task.test_dataset.data.tobytes())
    test_digest.update(bytes(helper.task.test_dataset.targets))
    coordinates = sum(v.numel() for k, v in helper.task.model.state_dict().items() if not helper.task.check_ignored_weights(k))
    return dict(partition_digest=actual_partition, malicious_client_ids=helper.task.adversaries,
                coordinates=coordinates,
                initial_model_digest=ModelUpdate(None, 0, helper.task.model.state_dict(), 0).digest(),
                initial_local_model_digest=ModelUpdate(None, 0, helper.task.local_model.state_dict(), 0).digest(),
                dataset_digest=data_digest.hexdigest(), test_dataset_digest=test_digest.hexdigest())


def run_worker(job, manifest, output, policy, resume, attempt, population_record=None, diagnostics_factory=None):
    import torch
    import yaml
    from torch.utils.tensorboard import SummaryWriter
    import training
    from core.round_context import RoundContext
    from helper import Helper
    from tasks.fl.fl_user import FLUser
    from utils.krum_diagnostics import PredictionObserver
    from utils.argiope_nontarget_observer import NonTargetObserver
    from aggregation.distance import pairwise_squared_l2

    output = Path(output)
    directory = output / 'jobs' / job['id']
    rounds = job['rounds']
    epoch, helper, owns_execution = 0, None, False
    parallel_pool = None
    attempt_path = directory / 'attempts' / attempt
    directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    try:
        with exclusive_lock(output / '.execution.lock'):
            owns_execution = True
            torch.set_num_threads(policy['cpu_threads'])
            torch.set_num_interop_threads(1)
            available = available_resources()
            estimate = resources(job, manifest['model'], policy['distance_device'])
            # Allowance for the client worker processes (dataset copy, model,
            # optimizer, CUDA context). The defaults were sized on the paper's
            # server; override with --worker-host-headroom-gib/--worker-gpu-headroom-gib.
            estimate['parallel_worker_host_headroom_gib'] = policy.get('worker_host_headroom_gib', 48.0)
            estimate['parallel_worker_gpu_headroom_gib'] = policy.get('worker_gpu_headroom_gib', 40.0)
            problems = []
            host_needed = estimate['estimated_host_budget_gib'] + estimate['parallel_worker_host_headroom_gib']
            if available['host_available_gib'] is not None and host_needed >= available['host_available_gib']:
                problems.append(f"projected host memory {host_needed:.1f} GiB exceeds the "
                                f"{available['host_available_gib']:.1f} GiB available")
            require(shutil.disk_usage(directory).free / 2**30 > 1, 'insufficient free disk for experiment logs')
            if policy['training_device'] == 'cuda':
                require(torch.cuda.is_available(),
                        'CUDA training requested but torch.cuda.is_available() is False; install a CUDA '
                        'build of PyTorch or pass --device cpu --distance-device cpu')
                free, _ = torch.cuda.mem_get_info(0)
                gpu_needed = estimate['estimated_gpu_budget_gib'] + estimate['parallel_worker_gpu_headroom_gib']
                if gpu_needed >= free / 2**30:
                    problems.append(f"projected GPU memory {gpu_needed:.1f} GiB exceeds the "
                                    f"{free / 2**30:.1f} GiB free on cuda:0")
            if problems:
                message = '; '.join(problems) + ' (planning estimate; see "resources" in runtime_manifest.json)'
                require(policy.get('resource_check', 'strict') != 'strict',
                        message + '. Lower the headroom options or pass --resource-check warn to continue')
                logging.warning('Resource check: %s', message)
            require(policy['training_device'] == 'cuda' or policy['distance_device'] == 'cpu', 'CPU training policy requires CPU distances')
            env = runtime_environment(torch, policy)
            from utils.parallel_clients import ParallelClients, DEFAULT_WORKERS, WORKER_CPU_THREADS, SEED_POLICY
            workers = policy.get('workers', DEFAULT_WORKERS)
            execution = dict(policy=policy, environment=env, parallel_training=dict(workers=workers, worker_cpu_threads=WORKER_CPU_THREADS, seed_policy=SEED_POLICY, global_seed=job['training_seed'], client_results_order='prepared_client_order'))
            signature = digest(dict(job=job, source_signature=manifest['source_signature'], execution=execution))
            require(not (directory / 'round_metrics.jsonl').exists(),
                    'incomplete no-checkpoint job cannot resume; preserve its directory and restart in a fresh output namespace')
            config = yaml.safe_load((ROOT / job['config']).read_text())
            config.update(device=policy['training_device'], aggregation_device='cpu', distance_device=policy['distance_device'],
                          current_time='paper-matrix', commit='none')

            def scoped_folders(self):
                self.params.folder_path = str(directory)
                self.tb_writer = None

            with patch.object(Helper, 'make_folders', scoped_folders):
                helper = Helper(config)
            pop = population_record if population_record is not None else population(job['N'])
            require(len(pop['client_orders']) >= rounds, 'insufficient prepared client-order rounds')
            identity = initialized_identity(helper, pop)
            require(identity['coordinates'] == manifest['model']['coordinates'], 'actual model payload differs from resource/work plan')
            runtime_record = dict(identity=identity, execution=execution,
                                  common_config_digest=job['common_config_digest'], source_signature=manifest['source_signature'])
            reference = output / 'populations' / f"n{job['N']}_trainseed{job['training_seed']}_runtime.json"
            if reference.exists():
                require(json.loads(reference.read_text()) == runtime_record, 'same-N initialization, data, execution, or environment differs')
            else:
                write_json(reference, runtime_record)
            parallel_pool = ParallelClients(config, helper, identity, job['training_seed'], workers=workers)
            epoch, rows, nodes, positions = 0, [], [], []
            project_records(directory, rows, nodes, positions)
            helper.tb_writer = SummaryWriter(str(directory / 'tensorboard'))
            write_json(directory / 'runtime_manifest.json', dict(job=job, signature=signature, execution=execution,
                       identity=identity, config=helper.params.to_dict(), resources=estimate))
            write_json(directory / 'status.json', dict(status='running', completed_rounds=epoch, attempt=attempt, pid=os.getpid()))
            original_loss = helper.attack.compute_blind_loss
            counts = dict(loss=0.0, batches=0)

            def observed_loss(*args, **kwargs):
                loss = original_loss(*args, **kwargs)
                value = float(loss.detach())
                if not math.isfinite(value):
                    raise FloatingPointError(f'nonfinite client training loss at round {epoch}')
                counts['loss'] += value
                counts['batches'] += 1
                return loss

            helper.attack.compute_blind_loss = observed_loss
            original_update = helper.task.get_model_update

            def host_update(*args, **kwargs):
                update = original_update(*args, **kwargs)
                return update if next(iter(update.state_dict.values())).device.type == 'cpu' else update.to('cpu')

            for epoch in range(epoch + 1, rounds + 1):
                logging.info("START %s round %s/%s", job["id"], epoch, rounds)
                started = time.perf_counter()
                order = pop['client_orders'][epoch-1]
                active_malicious = pop['malicious_client_ids'] if job['attack_enabled'] else []
                participants = [FLUser(i, compromised=(i in active_malicious),
                                      train_loader=helper.task.fl_train_loaders[i]) for pos, i in enumerate(order)]
                require(sum(u.compromised for u in participants) == len(active_malicious), 'malicious count mismatch')
                counts.update(loss=0.0, batches=0)
                updates, parallel_counts = parallel_pool.train(helper, epoch, participants)
                counts.update(parallel_counts)
                train_seconds = time.perf_counter() - started
                require([u.participant_id for u in updates] == order, 'client output ordering changed')
                require({u.participant_id for u in updates if u.metadata.get('malicious_leaf')} == set(active_malicious), 'malicious submissions differ')
                require(len(updates) == len({u.participant_id for u in updates}) == job['N'], 'missing/duplicate submission')
                require(all(v.device.type == 'cpu' for u in updates for v in u.state_dict.values()), 'updates were not staged to host')
                updates.sort(key=lambda u: u.participant_id)
                aggregator = training.make_aggregation_function(helper)
                protocol = training.make_protocol(helper)

                def distances(items):
                    return pairwise_squared_l2(items, device=policy['distance_device'])

                active_pop = {**pop, 'malicious_client_ids': active_malicious}
                observer = diagnostics_factory(job, epoch, helper, active_pop) if diagnostics_factory else None
                with training._distance_function_context(distances):
                    with observer.observe() if observer else nullcontext():
                        result = protocol.execute(updates, aggregator, RoundContext(epoch, list(range(job['N'])), job['N'], job['N']))
                node_rows, position = validate_result(job, result, epoch)
                if observer:
                    node_rows, position = observer.enrich(result, node_rows, position)
                require(result.metadata['total_distance_tensor_elements_processed'] == job['expected_work']['pairs'] * manifest['model']['coordinates'], 'wrong distance coordinate count')
                accepted = result.update.to(helper.params.device)
                helper.task.apply_global_update(accepted, helper.task.model)
                del accepted, updates
                evaluation_started = time.perf_counter()
                evaluations = []
                for backdoor in (False, True):
                    predictions = PredictionObserver(helper.params.backdoor_label)
                    nontarget = NonTargetObserver(helper.params.backdoor_label) if backdoor else None
                    with predictions.observe(helper.task), nontarget.observe(helper) if nontarget else nullcontext():
                        accuracy = training.test(helper, epoch, backdoor=backdoor)
                    summary = predictions.summary()
                    if nontarget is not None:
                        summary.update(nontarget.summary())
                    summary['loss'] = float(helper.task.metrics[1].get_main_metric_value())
                    require(math.isfinite(summary['loss']) and math.isfinite(accuracy), 'nonfinite evaluation')
                    evaluations.append(dict(accuracy=float(accuracy), **{k:v for k,v in summary.items() if k != 'accuracy'}))
                clean, backdoor = evaluations
                row = {k:v for k,v in result.metadata.items() if k not in ('tree_records', 'tree_topology')}
                row.update(job_id=job['id'], round_id=epoch, clean_accuracy=clean['accuracy'], backdoor_accuracy=backdoor['accuracy'],
                           clean_loss=clean['loss'], backdoor_loss=backdoor['loss'], mean_training_loss=counts['loss']/counts['batches'],
                           training_batches=counts['batches'], training_seconds=train_seconds,
                           evaluation_seconds=time.perf_counter()-evaluation_started, round_seconds=time.perf_counter()-started,
                           num_malicious_submitted=len(active_malicious), malicious_client_ids_global=active_malicious,
                           attack_enabled=job['attack_enabled'], configured_adversary_bound=job['f'],
                           selected_client_ids=order, num_malicious_selected=len(active_malicious),
                           malicious_client_ids_selected=[i for i in order if i in set(active_malicious)],
                           clean_predictions=clean, triggered_predictions=backdoor,
                           topology_digest=position['topology_digest'] if position else None)
                helper.best_acc = max(helper.best_acc, clean['accuracy'])
                del result
                rows.append(row)
                nodes.extend(node_rows)
                if position is not None:
                    positions.append(position)
                project_records(directory, rows, nodes, positions)
                for key in ('clean_accuracy', 'backdoor_accuracy', 'clean_loss', 'backdoor_loss', 'mean_training_loss',
                            'aggregation_wall_time_seconds', 'sequential_simulator_wall_time', 'critical_path_wall_time',
                            'round_seconds', 'total_pairwise_distance_evaluations'):
                    helper.tb_writer.add_scalar('Matrix/' + key, row[key], epoch)
                helper.tb_writer.flush()
                write_json(directory / 'status.json', dict(status='running', completed_rounds=epoch, attempt=attempt, pid=os.getpid()))
                logging.info('%s', json.dumps(dict(job=job['id'], round=epoch, clean=clean['accuracy'], ASR=backdoor['accuracy'],
                                      pairs=job['expected_work']['pairs'], checkpoint_committed=False)))
            write_json(directory / 'completion.json', dict(job_id=job['id'], completed_rounds=rounds,
                       source_signature=manifest['source_signature'], config_digest=job['config_digest'], signature=signature,
                       execution=execution, checkpoint_policy='disabled',
                       metrics_sha256=file_digest(directory / 'round_metrics.jsonl')))
            write_json(directory / 'status.json', dict(status='complete', completed_rounds=rounds, attempt=attempt))
    except BaseException as error:
        if parallel_pool is not None:
            parallel_pool.close(force=True)
            parallel_pool = None
        write_json(attempt_path.with_suffix('.failure.json'), dict(round=epoch, error=repr(error), traceback=traceback.format_exc()))
        if owns_execution:
            write_json(directory / 'status.json', dict(status='failed', failed_round=epoch, attempt=attempt, error=repr(error)))
        raise
    finally:
        if parallel_pool is not None:
            parallel_pool.close()
        if helper is not None and helper.tb_writer is not None:
            helper.tb_writer.close()
