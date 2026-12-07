import itertools

import pytest

from argiope.tree import build_tree
from security.thresholds import krum_fault_threshold, nnm_fault_threshold
from security.tree_compromise import simulate_tree_compromise, propagate_tree


def test_paper_thresholds_and_invalid_sizes():
    assert krum_fault_threshold(10) == 3
    assert nnm_fault_threshold(10) == 4
    for function, size in [(krum_fault_threshold, 2), (nnm_fault_threshold, 0), (nnm_fault_threshold, 2.5)]:
        with pytest.raises(ValueError):
            function(size)


@pytest.mark.parametrize("threshold", ["krum", "nnm"])
def test_zero_byzantine_and_all_corrupt(threshold):
    for f, expected in [(0, 0.), (25, 1.)]:
        result = simulate_tree_compromise(N=25, f=f, fanouts=[5, 5], threshold=threshold, trials=100, seed=7)
        assert result["estimated_probability"] == expected
        assert result["confidence_interval_95_wilson"][0] <= expected <= result["confidence_interval_95_wilson"][1]


def test_manual_tiny_examples_and_exact_leaf_count():
    tree = build_tree([str(i) for i in range(9)], [3, 3], randomize=False)
    # NNM tau(3)=1: two corrupt siblings compromise one parent, not the root.
    assert propagate_tree(tree, {"0", "1"}, nnm_fault_threshold) == (False, [1, 0])
    assert propagate_tree(tree, {"0", "1", "3", "4"}, nnm_fault_threshold) == (True, [2, 1])
    # Krum tau(3)=0: one corrupt descendant compromises the path.
    assert propagate_tree(tree, {"0"}, krum_fault_threshold) == (True, [1, 1])


def test_monte_carlo_matches_exact_enumeration_and_reproduces():
    leaves = [str(i) for i in range(9)]
    tree = build_tree(leaves, [3, 3], randomize=False)
    all_placements = list(itertools.combinations(leaves, 4))
    exact = sum(propagate_tree(tree, set(c), nnm_fault_threshold)[0] for c in all_placements) / len(all_placements)
    kwargs = dict(N=9, f=4, fanouts=[3, 3], threshold="nnm", seed=19)
    small = simulate_tree_compromise(**kwargs, trials=3000)
    large = simulate_tree_compromise(**kwargs, trials=30000)
    assert large == simulate_tree_compromise(**kwargs, trials=30000)
    assert abs(large["estimated_probability"] - exact) < 0.015
    assert abs(large["estimated_probability"] - small["estimated_probability"]) < 0.04
    assert len(large["per_level_statistics"]) == 2


@pytest.mark.parametrize("kwargs", [dict(N=24, f=2, fanouts=[5, 5]),
    dict(N=25, f=26, fanouts=[5, 5]), dict(N=25, f=1, fanouts=[5, 5], trials=0)])
def test_simulation_validation(kwargs):
    with pytest.raises(ValueError):
        simulate_tree_compromise(**kwargs)
