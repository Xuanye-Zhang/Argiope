"""Synthetic aggregation speed benchmark (Section 5.2, Figure 3).

Every participant submits one benign float32 update of dimension ``D`` drawn from a
standard normal distribution that depends only on (seed, D, participant), so flat and
tree runs aggregate exactly the same inputs. Flat aggregation runs one reducer over all
``N`` updates with ``f = floor((N-1)/3)``. Tree aggregation runs the same reducers as
the CIFAR-10 experiments (``argiope.execution.local_aggregation``) at every node, with
the node threshold ``tau(m)`` and, for Multi-Krum, ``k = m - tau(m) - 2``.

The reported speed-up is the paper's metric: total time of all aggregations in the
tree versus one flat aggregation. Input generation is timed separately and excluded.
Trees are evaluated depth first, so at most one group of inputs per level is resident.
No dataset, model or training code is imported.
"""

from __future__ import annotations

import hashlib
import math
import statistics
import time

from security.thresholds import threshold_rule
from utils.argiope_paper_matrix import distance_work, require

METHODS = ('krum', 'multi-krum', 'nnm-tm')
RESNET18_DIMENSION = 11_183_562  # Coordinates of the CIFAR-10 ResNet-18 update.
SMALL_DIMENSION = 1_024  # 4 KiB float32 model.

# Figure 3 panels: square trees with ResNet-18 updates, depth with fan-out 15, and
# square trees up to m = 99 with a 4 KiB model.
PRESETS = {
    'fig3a': dict(trees=[(10, 10), (15, 15), (20, 20), (25, 25)],
                  dimension=RESNET18_DIMENSION, methods=METHODS),
    'fig3b': dict(trees=[(15, 15), (15, 15, 15), (15, 15, 15, 15)],
                  dimension=SMALL_DIMENSION, methods=('krum', 'nnm-tm')),
    'fig3c': dict(trees=[(m, m) for m in range(9, 100, 9)],
                  dimension=SMALL_DIMENSION, methods=('krum', 'nnm-tm')),
}


def node_threshold(method: str, m: int) -> int:
    """Node threshold tau(m): Krum/Multi-Krum floor((m-3)/2), NNM floor((m-1)/2)."""
    return threshold_rule('nnm' if method == 'nnm-tm' else 'krum')(m)


def make_reducer(method: str, n: int, f: int):
    """Robust rule over ``n`` inputs with bound ``f``; Multi-Krum uses k = n - f - 2."""
    from aggregation.krum import Krum, MultiKrum
    from aggregation.nnm import NNMAggregation
    from aggregation.trimmed_mean import TrimmedMean
    if method == 'krum':
        return Krum(num_byzantine=f)
    if method == 'multi-krum':
        return MultiKrum(num_byzantine=f, k=n - f - 2)
    if method == 'nnm-tm':
        return NNMAggregation(num_byzantine=f, base_aggregation=TrimmedMean(num_byzantine=f))
    raise ValueError(f'unknown method {method!r}; choose from {", ".join(METHODS)}')


def case(method: str, n: int, fanouts=()) -> dict:
    """Describe one benchmark case. ``fanouts`` is bottom-up; empty means flat."""
    require(method in METHODS, f'unknown method {method!r}')
    fanouts = tuple(fanouts)
    require(not fanouts or math.prod(fanouts) == n, 'product of fan-outs must equal N')
    structure = 'tree_' + 'x'.join(map(str, fanouts)) if fanouts else 'flat'
    if fanouts:
        local_f = [node_threshold(method, m) for m in fanouts]
        k = [m - f - 2 for m, f in zip(fanouts, local_f)] if method == 'multi-krum' else None
    else:
        local_f = [(n - 1) // 3]
        k = [n - local_f[0] - 2] if method == 'multi-krum' else None
    return dict(id=f'n{n}_{structure}_{method}', N=n, method=method, fanouts=list(fanouts),
                local_f=local_f, multi_krum_k=k, work=distance_work(n, fanouts))


def estimate_memory_gib(c: dict, dimension: int) -> float:
    """Planning estimate of peak working memory (inputs, reducer scratch, distances)."""
    b = 4 * dimension
    scratch = {'krum': 2, 'multi-krum': 3, 'nnm-tm': 6}[c['method']]
    if c['fanouts']:
        width = max(c['fanouts'])
        resident = (sum(c['fanouts']) + scratch * width) * b + width * width * 8
    else:
        resident = scratch * c['N'] * b + c['N'] * c['N'] * 8
    return (1.35 * resident + 64 * 2**20) / 2**30


def sync(device) -> None:
    import torch
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


def leaf(participant: int, dimension: int, seed: int, device='cpu'):
    """Benign update of shape [dimension]; generated on CPU so it is device independent."""
    import torch
    from core.model_update import ModelUpdate
    key = int.from_bytes(hashlib.sha256(f'{seed}:{dimension}:{participant}'.encode()).digest()[:8],
                         'big') & ((1 << 63) - 1)
    generator = torch.Generator(device='cpu').manual_seed(key)
    value = torch.randn(dimension, generator=generator, dtype=torch.float32).to(device)
    return ModelUpdate(participant, 1, {'weight': value}, 1, {'malicious_leaf': False})


def execute(c: dict, dimension: int, device='cpu', seed: int = 1234):
    """Aggregate once; return the root update and per-trial timings and work counters."""
    import torch
    from aggregation.work import aggregation_work
    from argiope.execution import local_aggregation
    from argiope.seeds import effective_tree_seed
    from argiope.tree import build_tree

    timings = dict(generation=0.0, pure=0.0)
    level_times, level_pairs = {}, {}
    totals = dict(pairs=0, invocations=0)

    def source(i):
        begin = time.perf_counter()
        update = leaf(i, dimension, seed, device)
        sync(device)
        timings['generation'] += time.perf_counter() - begin
        return update

    def aggregate(reducer, inputs, level):
        sync(device)
        begin = time.perf_counter()
        output = reducer.aggregate(inputs)
        sync(device)
        elapsed = time.perf_counter() - begin
        timings['pure'] += elapsed
        pairs = aggregation_work(output, len(inputs))['pairwise_distance_evaluations']
        level_times.setdefault(level, []).append(elapsed)
        level_pairs.setdefault(level, []).append(pairs)
        totals['pairs'] += pairs
        totals['invocations'] += 1
        return output

    sync(device)
    started = time.perf_counter()
    with torch.no_grad():
        if not c['fanouts']:
            reducer = make_reducer(c['method'], c['N'], c['local_f'][0])
            output = aggregate(reducer, [source(i) for i in range(c['N'])], 1)
        else:
            tree = build_tree([f'leaf:{i}' for i in range(c['N'])], c['fanouts'],
                              seed=effective_tree_seed(seed, 1, 'per_round'), randomize=True)
            nodes = {node.node_id: node for level in tree.levels for node in level}
            reducers = [local_aggregation(make_reducer(c['method'], m, f), f, m)
                        for m, f in zip(c['fanouts'], c['local_f'])]

            def visit(key):
                if key.startswith('leaf:'):
                    return source(int(key.split(':', 1)[1]))
                node = nodes[key]
                children = [visit(child) for child in node.child_ids]
                return aggregate(reducers[node.level - 1], children, node.level)

            output = visit(tree.levels[-1][0].node_id)
    sync(device)
    total = time.perf_counter() - started
    work = c['work']
    critical_pairs = sum(max(v) for v in level_pairs.values())
    require(totals['pairs'] == work['pairs'] and totals['invocations'] == work['invocations']
            and critical_pairs == work['critical_pairs'],
            'measured pairwise-distance work differs from the analytical count')
    return output, dict(
        aggregation_seconds=timings['pure'],
        participant_path_seconds=sum(max(v) for v in level_times.values()),
        generation_seconds=timings['generation'],
        total_seconds=total,
    )


def summary_statistics(values) -> dict:
    require(bool(values) and all(math.isfinite(x) and x >= 0 for x in values), 'invalid timings')
    ordered = sorted(values)
    q = statistics.quantiles(ordered, n=4, method='inclusive') if len(ordered) > 1 else ordered * 3
    return dict(median=statistics.median(ordered), q25=q[0], q75=q[2],
                min=ordered[0], max=ordered[-1], samples=len(ordered))


def measure(c: dict, dimension: int, device='cpu', seed: int = 1234,
            warmup: int = 1, repetitions: int = 5) -> dict:
    """Warm up, then time ``repetitions`` identical aggregations of the same inputs."""
    require(warmup >= 0 and repetitions >= 1, 'warmup >= 0 and repetitions >= 1 required')
    for _ in range(warmup):
        execute(c, dimension, device, seed)
    trials, digests = [], set()
    for _ in range(repetitions):
        output, trial = execute(c, dimension, device, seed)
        digests.add(output.digest())
        trials.append(trial)
        del output
    require(len(digests) == 1, 'repeated aggregations of identical inputs differ')
    return dict(timing={key: summary_statistics([t[key] for t in trials]) for key in trials[0]},
                trials=trials, output_digest=digests.pop())
