import itertools
from math import comb

import pytest

from argiope.tree import build_tree
from security.resilience import (deterministic_bound, round_compromise_probability,
                                 single_node_compromise)
from security.thresholds import krum_fault_threshold, nnm_fault_threshold
from security.tree_compromise import propagate_tree, simulate_tree_compromise


@pytest.mark.parametrize("fanouts,f,rule,name", [
    ([3, 3], 4, nnm_fault_threshold, "nnm"),
    ([3, 3], 2, krum_fault_threshold, "krum"),
    ([2, 2, 2], 3, nnm_fault_threshold, "nnm"),
    ([3, 4], 5, nnm_fault_threshold, "nnm"),
])
def test_exact_probability_matches_full_enumeration(fanouts, f, rule, name):
    n = 1
    for m in fanouts:
        n *= m
    leaves = [str(i) for i in range(n)]
    tree = build_tree(leaves, fanouts, randomize=False)
    placements = list(itertools.combinations(leaves, f))
    enumerated = sum(propagate_tree(tree, set(c), rule)[0] for c in placements) / len(placements)
    exact = round_compromise_probability(N=n, f=f, fanouts=fanouts, threshold=name)
    assert exact == pytest.approx(enumerated, rel=1e-12, abs=1e-15)


def test_exact_probability_agrees_with_monte_carlo():
    exact = round_compromise_probability(N=81, f=26, fanouts=[9, 9], threshold="krum")
    mc = simulate_tree_compromise(N=81, f=26, fanouts=[9, 9], threshold="krum", trials=20000, seed=3)
    low, high = mc["confidence_interval_95_wilson"]
    assert low <= exact <= high


# Values printed in Table 2 of the paper (three significant digits).
@pytest.mark.parametrize("fanouts,krum,nnm", [
    ((11, 11), 0.0503, 0.0123e-6),
    ((7, 17), 0.350, 0.0185e-7),
    ((15, 15), 0.0165e-2, 0.0234e-11),
    ((9, 25), 0.0122, 0.0197e-12),
    ((9, 9, 9), 0.460, 0.0379e-14),
])
def test_reproduces_paper_table2(fanouts, krum, nnm):
    n = 1
    for m in fanouts:
        n *= m
    f = (n - 1) // 3
    assert round_compromise_probability(N=n, f=f, fanouts=list(fanouts), threshold="krum") == pytest.approx(krum, rel=6e-3)
    assert round_compromise_probability(N=n, f=f, fanouts=list(fanouts), threshold="nnm") == pytest.approx(nnm, rel=6e-3)


def test_corollary_and_single_node():
    # Section 4.3: NNM on 15x15 tolerates any 63 Byzantine participants, 15x15x15 any 511.
    assert deterministic_bound([15, 15], "nnm") - 1 == 63
    assert deterministic_bound([15, 15, 15], "nnm") - 1 == 511
    assert round_compromise_probability(N=225, f=63, fanouts=[15, 15], threshold="nnm") == 0.0
    assert round_compromise_probability(N=225, f=64, fanouts=[15, 15], threshold="nnm") > 0.0
    # Equation (1) for a single group equals the hypergeometric tail.
    expected = sum(comb(5, c) * comb(15, 5 - c) for c in range(2, 6)) / comb(20, 5)
    assert single_node_compromise(5, 20, 5, tau=1) == pytest.approx(expected)
