"""Exact round-compromise probability of Section 4.3 (Equations (1)-(2)).

Notation follows the paper. A tree has bottom-up fan-outs ``m_1, ..., m_d`` over
``N = prod(m_l)`` participants, ``f`` of which are Byzantine and placed by a
uniformly random bijection. ``n_l = prod_{i<=l} m_i`` is the number of
participants below one node at level ``l``. A node at level ``l >= 1`` is
compromised if more than ``tau(m_l)`` of its children are compromised; a
participant (level 0) is compromised iff it is Byzantine.

Instead of the cumulative form ``R_l(j | N, f)`` of Equation (2), the
implementation propagates the full distribution of the *number* of compromised
nodes, drawing subtrees from the pool one at a time exactly as in the proof of
Theorem 4.2. The root-compromise probability is then a sum of non-negative
terms, which keeps tiny probabilities (e.g. 1e-121 in Table 2) accurate in
float64 instead of computing ``1 - R`` with catastrophic cancellation.
"""

from fractions import Fraction
from math import comb, prod

import numpy as np

from argiope.tree import validate_fanouts
from security.thresholds import threshold_rule


def single_node_compromise(m, N, f, tau):
    """Equation (1): q_m(N, f) = sum_{c > tau} h_m(c, N, f), computed exactly."""
    if not (0 <= f <= N and 1 <= m <= N):
        raise ValueError("require 0 <= f <= N and 1 <= m <= N")
    total = sum(comb(f, c) * comb(N - f, m - c) for c in range(tau + 1, min(m, f) + 1))
    return float(Fraction(total, comb(N, m)))


def deterministic_bound(fanouts, threshold="nnm"):
    """Corollary 4.3: no round is compromised if f < prod_l (tau(m_l) + 1)."""
    rule = threshold_rule(threshold)
    return prod(rule(m) + 1 for m in fanouts)


def _log_factorials(n):
    return np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, n + 1, dtype=np.float64)))))


def _log_comb(log_fact, a, b):
    """Elementwise log C(a, b); -inf where the coefficient is zero."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
    out = np.full(a.shape, -np.inf)
    valid = (b >= 0) & (b <= a)
    out[valid] = log_fact[a[valid]] - log_fact[b[valid]] - log_fact[a[valid] - b[valid]]
    return out


def _count_distribution(q, n, nodes, max_f, log_fact):
    """Distribution of compromised nodes among ``nodes`` sibling subtrees.

    Each subtree holds ``n`` participants and is compromised with probability
    ``q[c]`` given ``c`` Byzantine participants inside it. Returns ``D`` with
    shape [max_f + 1, nodes + 1], where ``D[f, k]`` is the probability that
    exactly ``k`` subtrees are compromised when the pool of ``nodes * n``
    participants contains ``f`` Byzantine ones (rows with f > nodes * n are 0).
    """
    f = np.arange(max_f + 1)
    dist = np.zeros((max_f + 1, 1))
    dist[0, 0] = 1.0  # Empty pool: no Byzantine participants, no compromised node.
    for s in range(1, nodes + 1):
        pool = s * n
        new = np.zeros((max_f + 1, s + 1))
        log_total = _log_comb(log_fact, pool, n)
        for c in range(min(n, max_f) + 1):
            # h_n(c, pool, f): the first subtree draws c of the f Byzantine participants.
            h = np.exp(_log_comb(log_fact, f, c) + _log_comb(log_fact, pool - f, n - c) - log_total)
            rest = np.zeros((max_f + 1, s))
            rest[c:] = dist[:max_f + 1 - c]  # Remaining pool holds f - c Byzantine.
            weighted = h[:, None] * rest
            new[:, 1:] += q[c] * weighted        # First subtree compromised.
            new[:, :s] += (1.0 - q[c]) * weighted  # First subtree not compromised.
        dist = new
    return dist


def round_compromise_probability(*, N, f, fanouts, threshold="nnm"):
    """Theorem 4.2: Pr[round compromised] = 1 - R_{d-1}(tau(m_d) | N, f).

    ``fanouts`` are ordered bottom-up (leaf fan-out first), as in the paper's
    ``m x m`` notation where the first factor is the size of participant groups.
    """
    if type(N) is not int or type(f) is not int or not 0 <= f <= N:
        raise ValueError("require integers N and 0 <= f <= N")
    validate_fanouts(list(fanouts), N)
    rule = threshold_rule(threshold)
    taus = [rule(m) for m in fanouts]
    log_fact = _log_factorials(N)

    # Level 1: a node is compromised iff more than tau(m_1) of its participants are Byzantine.
    n = fanouts[0]
    q = np.array([float(c > taus[0]) for c in range(min(n, f) + 1)])
    for level in range(1, len(fanouts)):
        dist = _count_distribution(q, n, fanouts[level], f, log_fact)
        n *= fanouts[level]
        tau = taus[level]
        # u_{l+1}(c) = 1 - q: more than tau(m_{l+1}) compromised children.
        q = dist[:min(n, f) + 1, tau + 1:].sum(axis=1)
    return float(min(1.0, max(0.0, q[f])))


def resilience_table(configurations, *, thresholds=("krum", "nnm")):
    """Rows of Table 2 for ``(fanouts, f)`` pairs; ``f=None`` uses floor((N-1)/3)."""
    rows = []
    for fanouts, f in configurations:
        N = prod(fanouts)
        f = (N - 1) // 3 if f is None else f
        row = dict(tree="x".join(map(str, fanouts)), N=N, f=f)
        for name in thresholds:
            row[name] = round_compromise_probability(N=N, f=f, fanouts=list(fanouts), threshold=name)
            row[f"{name}_deterministic_bound"] = deterministic_bound(fanouts, name)
        rows.append(row)
    return rows
