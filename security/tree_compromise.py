"""Fast batched Monte Carlo of the symbolic threshold propagation model.

This is an independent cross-check. The exact probability of Theorem 4.2 /
Table 2 is computed by :func:`security.resilience.round_compromise_probability`.
"""

import math
import numpy as np

from argiope.tree import validate_fanouts
from security.thresholds import threshold_rule

# Bottom-up fan-outs evaluated in Table 2 of the paper.
PAPER_FANOUTS = ((11, 11), (7, 17), (15, 15), (9, 25), (21, 21),
                (9, 49), (9, 9, 9), (27, 27), (15, 15, 15), (45, 75))


def propagate_tree(tree, corrupt_leaf_ids, rule):
    """Deterministic topology evaluator for manual/exhaustive tiny checks."""
    corrupt_leaf_ids = set(corrupt_leaf_ids)
    if not set(corrupt_leaf_ids).issubset(tree.leaf_ids):
        raise ValueError("unknown corrupt leaf ID")
    current = {k: k in corrupt_leaf_ids for k in tree.leaf_ids}
    counts = []
    for nodes in tree.levels:
        current = {node.node_id: sum(current[k] for k in node.child_ids) > rule(len(node.child_ids))
                   for node in nodes}
        counts.append(sum(current.values()))
    return bool(next(iter(current.values()))), counts


def simulate_tree_compromise(*, N, f, fanouts, threshold="krum", trials=10000, seed=0):
    validate_fanouts(fanouts, N)
    if type(N) is not int or type(f) is not int or not 0 <= f <= N:
        raise ValueError("require integer N and 0 <= f <= N")
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be an explicit nonnegative integer")
    rule = threshold_rule(threshold)
    taus = [rule(m) for m in fanouts]
    rng = np.random.default_rng(seed)
    counts_sum = np.zeros(len(fanouts), dtype=np.int64)
    counts_sq = np.zeros(len(fanouts), dtype=np.float64)
    compromised, done = 0, 0
    nodes_per_level, remaining = [], N
    for m in fanouts:
        remaining //= m
        nodes_per_level.append(remaining)
    while done < trials:
        batch = min(512, trials - done)
        state = np.zeros((batch, N), dtype=np.bool_)
        state[:, :f] = True  # Exactly f; never independent Bernoulli placement.
        for level, (m, tau) in enumerate(zip(fanouts, taus)):
            state = rng.permuted(state, axis=1)
            state = state.reshape(batch, -1, m).sum(axis=2) > tau
            counts = state.sum(axis=1)
            counts_sum[level] += counts.sum()
            counts_sq[level] += np.square(counts.astype(np.float64)).sum()
        compromised += int(state[:, 0].sum())
        done += batch
    p, z = compromised / trials, 1.959963984540054
    denom = 1 + z*z/trials
    center = (p + z*z/(2*trials)) / denom
    half = z * math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials)) / denom
    means = counts_sum / trials
    return {
        "N": N, "f": f, "fanouts": list(fanouts), "threshold_rule": threshold,
        "thresholds": taus, "trials": trials, "seed": seed,
        "rng": "numpy.default_rng; independent row permutations; batch=512",
        "compromised_trials": compromised, "estimated_probability": p,
        "standard_error": math.sqrt(p*(1-p)/trials),
        "confidence_interval_95_wilson": [0. if compromised == 0 else max(0., center-half),
                                           1. if compromised == trials else min(1., center+half)],
        "per_level_statistics": [{
            "level": i+1, "node_count": nodes_per_level[i],
            "mean_compromised_nodes": float(means[i]),
            "mean_compromised_fraction": float(means[i]/nodes_per_level[i]),
            "std_compromised_nodes": math.sqrt(max(0., counts_sq[i]/trials-means[i]**2)),
        } for i in range(len(fanouts))],
    }
