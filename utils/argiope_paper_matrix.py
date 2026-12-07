"""Shared helpers for the CIFAR-10 runner: digests, population, work and resource estimates.

No training happens on import. ``population`` fixes the IID partition, the malicious
participant IDs and the per-round client order with seed 1, matching the RNG draws of
``tasks.fl.cifarfed_task`` so that the runtime can verify them.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SEED, ROUNDS = 1, 10  # Population seed; ROUNDS client orders in the base population.


def require(condition, message):
    if not condition:
        raise ValueError('Argiope: ' + message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def atomic_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def local_fs(fanouts, aggregation):
    return [(m - (3 if aggregation == 'krum' else 1)) // 2 for m in fanouts]


def distance_work(n, fanouts):
    if not fanouts:
        pairs = math.comb(n, 2)
        return dict(pairs=pairs, peak_pairs=pairs, critical_pairs=pairs, invocations=1,
                    nodes_by_level=[1], pairs_by_level=[pairs])
    require(math.prod(fanouts) == n, 'product of bottom-up fanouts must equal N')
    current, nodes, levels = n, [], []
    for m in fanouts:
        require(type(m) is int and m >= 3 and current % m == 0, 'invalid full-tree fanout')
        current //= m
        nodes.append(current)
        levels.append(current * math.comb(m, 2))
    require(current == 1, 'tree must have one root')
    return dict(pairs=sum(levels), peak_pairs=max(math.comb(m, 2) for m in fanouts),
                critical_pairs=sum(math.comb(m, 2) for m in fanouts), invocations=sum(nodes),
                nodes_by_level=nodes, pairs_by_level=levels)


def population(n):
    """Match existing IID partition/adversary RNG draws; pin client ordering."""
    rng = random.Random(SEED)
    shuffled = list(range(50000))
    rng.shuffle(shuffled)
    malicious = rng.sample(range(n), (n - 1) // 3)
    q, remainder = divmod(50000, n)
    partitions = []
    for i in range(n):
        start = i * q + min(i, remainder)
        partitions.append(shuffled[start:start + q + int(i < remainder)])
    orders = [rng.sample(range(n), n) for _ in range(ROUNDS)]
    return dict(N=n, f=(n - 1) // 3, seed=SEED, malicious_client_ids=malicious,
                partition_digest=hashlib.sha256(json.dumps(partitions, separators=(',', ':')).encode()).hexdigest(),
                participant_sample_counts=list(map(len, partitions)), client_orders=orders,
                client_order_policy='seeded legacy population RNG, then one permutation per absolute round')


def model_info():
    import torch
    from models.resnet_cifar import resnet18
    # Inspection must not consume the training RNG or initialize CUDA models.
    with torch.random.fork_rng(devices=[]):
        model = resnet18(pretrained=False, num_classes=10)
    values = [v for k, v in model.state_dict().items() if 'num_batches_tracked' not in k]
    return dict(class_name='models.resnet_cifar.ResNet',
                coordinates=sum(v.numel() for v in values),
                update_bytes=sum(v.numel() * v.element_size() for v in values),
                largest_tensor_coordinates=max(v.numel() for v in values))


def resources(job, info, distance_device='cpu'):
    n, b, d = job['N'], info['update_bytes'], info['coordinates']
    sizes = job['topology'] or [n]
    width = max(sizes)
    updates = n * b
    vectors = width * b
    matrix = width * width * 8
    if job['aggregation'] == 'nnm':
        mixed = width * b
        trim_workspace = width * info['largest_tensor_coordinates'] * 16
    else:
        mixed = trim_workspace = 0
    # Leaves remain referenced by the caller throughout tree execution. Parent
    # outputs overlap with leaves; use an intentionally conservative full pool.
    parents = updates if job['topology'] else 0
    host_raw = updates + max(vectors + matrix if distance_device == 'cpu' else 0,
                             parents + mixed + trim_workspace) + 2 * b
    host_budget = int(1.35 * host_raw + 2 * 2**30)
    gpu_budget = (vectors + matrix + 4 * b if distance_device == 'cuda' else 0) + 4 * 2**30
    work = job['expected_work']
    return dict(update_pool_gib=updates / 2**30,
                flat_distance_vector_pool_gib=n * b / 2**30,
                estimated_host_budget_gib=host_budget / 2**30,
                estimated_gpu_budget_gib=gpu_budget / 2**30,
                distance_coordinate_differences_per_round=work['pairs'] * d,
                logical_distance_pairs_per_round=work['pairs'],
                nnm_coordinate_additions_per_round=(sum(nodes * m * (m - f) * d
                    for nodes, m, f in zip(work['nodes_by_level'], sizes, job['local_f']))
                    if job['aggregation'] == 'nnm' else 0),
                estimated_checkpoints_gib=(job.get('rounds', 10)+1) * 2 * b / 2**30,
                estimate_note='Planning estimate, not a measured memory bound or FLOP count; 35% host headroom plus 2 GiB, 4 GiB GPU training allowance.')


def _windows_available_memory():
    """Available physical memory in bytes on Windows, otherwise None."""
    if os.name != 'nt':
        return None
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                    ('total_phys', ctypes.c_ulonglong), ('avail_phys', ctypes.c_ulonglong),
                    ('total_page', ctypes.c_ulonglong), ('avail_page', ctypes.c_ulonglong),
                    ('total_virtual', ctypes.c_ulonglong), ('avail_virtual', ctypes.c_ulonglong),
                    ('avail_extended', ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.length = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.avail_phys


def available_resources():
    """Best-effort free host/GPU memory; ``host_available_gib`` is None if unknown."""
    try:
        host = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (AttributeError, ValueError, OSError):  # Windows and macOS
        host = _windows_available_memory()
    try:
        fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        host = int(fields['MemAvailable'].strip().split()[0]) * 1024
    except (OSError, KeyError):
        pass
    try:
        limit = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        used = int(Path('/sys/fs/cgroup/memory.current').read_text())
        if limit != 'max':
            remaining = max(0, int(limit) - used)
            host = remaining if host is None else min(host, remaining)
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        # The worker performs a CUDA-visible-device-aware check with torch.
        text = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                                       text=True, stderr=subprocess.DEVNULL, timeout=10)
        gpu = [int(x) / 1024 for x in text.splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return dict(host_available_gib=None if host is None else host / 2**30, gpu_free_gib=gpu,
                disk_free_gib=shutil.disk_usage(ROOT).free / 2**30)


