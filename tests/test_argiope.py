import json
from math import prod
import random

import pytest
import torch

from aggregation.factory import build_aggregation
from aggregation.fedavg import FedAvg
from aggregation.krum import Krum
from argiope.tree import build_tree
from argiope.execution import ArgiopeTreeProtocol
from attacks.aggregator import SkipDefense, PerturbOutput
from core.model_update import ModelUpdate
from core.round_context import RoundContext
from security.tree_compromise import PAPER_FANOUTS


def source(n=25):
    return [ModelUpdate(i, 1, {"w": torch.tensor([float(i)])}, 1,
                        {"malicious_leaf": i == 0}) for i in range(n)]


def ctx(n=25):
    return RoundContext(1, list(range(n)), n, n)


@pytest.mark.parametrize("fanouts", PAPER_FANOUTS)
def test_tree_assigns_every_child_once_preserves_order(fanouts):
    current = [f"leaf:{i}" for i in range(prod(fanouts))]
    tree = build_tree(current, fanouts, seed=12)
    for m, nodes in zip(fanouts, tree.levels):
        children = [child for node in nodes for child in node.child_ids]
        assert sorted(children) == sorted(current)
        assert all(len(node.child_ids) == m for node in nodes)
        current = [node.node_id for node in nodes]
    assert len(current) == 1


def test_determinism_seed_variation_and_global_rng_untouched():
    leaves = [str(i) for i in range(25)]
    random.seed(17)
    state = random.getstate()
    tree = build_tree(leaves, [5, 5], seed=1)
    assert tree == build_tree(leaves, [5, 5], seed=1)
    assert tree != build_tree(leaves, [5, 5], seed=2)
    assert random.getstate() == state
    deterministic = build_tree(leaves, [5, 5], randomize=False)
    assert deterministic.levels[0][0].child_ids == tuple(leaves[:5])


@pytest.mark.parametrize("fanouts,n", [([5, 5], 24), ([5, 0], 0), ([], 1), ([2.5, 2], 5)])
def test_strict_fanouts(fanouts, n):
    with pytest.raises(ValueError, match="fanouts"):
        build_tree([str(i) for i in range(n)], fanouts)


def test_execution_records_and_exact_work():
    updates = source()
    result = ArgiopeTreeProtocol(fanouts=[5, 5], tree_seed=3).execute(updates, Krum(num_byzantine=2), ctx())
    md = result.metadata
    assert md["per_level_node_count"] == [5, 1]
    assert md["local_f_per_level"] == [1, 1]
    assert md["malicious_leaf_count"] == 1
    assert md["symbolic_compromise"] is None
    assert len(md["tree_records"]) == 6
    assert md["logical_work"]["number_of_aggregation_invocations"] == 6
    assert md["logical_work"]["pairwise_distance_evaluations"] == 60
    assert md["logical_work"]["distance_tensor_elements_processed"] == 60
    assert md["peak_node_work"]["pairwise_distance_evaluations"] == 10
    assert md["critical_path_work"]["pairwise_distance_evaluations"] == 20
    assert [w["pairwise_distance_evaluations"] for w in md["per_level_work"]] == [50, 10]
    assert result.update.digest() == md["tree_records"][-1]["output_digest"]
    digests = {f"leaf:{u.participant_id}": u.digest() for u in updates}
    for record in md["tree_records"]:
        assert record["child_digests"] == [digests[k] for k in record["child_ids"]]
        digests[record["node_id"]] = record["output_digest"]
    json.dumps(md)


def test_explicit_local_f_and_root_only_learning_rate():
    updates = source()
    result = ArgiopeTreeProtocol(fanouts=[5, 5], local_byzantine=[0, 0]).execute(
        updates, FedAvg(server_lr=0.2), ctx())
    assert result.update.state_dict["w"].item() == pytest.approx(12*0.2)
    with pytest.raises(ValueError, match="one nonnegative"):
        ArgiopeTreeProtocol(fanouts=[5, 5], local_byzantine=[0]).execute(updates, Krum(num_byzantine=0), ctx())


def test_nnm_tree_uses_explicit_reducer_and_rejects_incompatible_krum_bound():
    updates = source()
    aggregation = build_aggregation("nnm", num_byzantine=2, nnm_base_aggregation="median")
    result = ArgiopeTreeProtocol(fanouts=[5, 5]).execute(updates, aggregation, ctx())
    assert result.metadata["local_f_per_level"] == [2, 2]
    assert result.metadata["logical_work"]["pairwise_distance_evaluations"] == 60
    incompatible = build_aggregation("nnm", num_byzantine=2, nnm_base_aggregation="krum")
    with pytest.raises(ValueError, match="m >= 2f"):
        ArgiopeTreeProtocol(fanouts=[5, 5]).execute(updates, incompatible, ctx())
    valid = ArgiopeTreeProtocol(fanouts=[5, 5], local_byzantine=[1, 1]).execute(updates, incompatible, ctx())
    assert valid.metadata["logical_work"]["pairwise_distance_evaluations"] == 120


def test_internal_attack_only_selected_node_and_output_propagates():
    updates = source()
    updates[4].state_dict["w"].fill_(1000)
    aggregation = Krum(num_byzantine=1)
    honest = ArgiopeTreeProtocol(fanouts=[5, 5], randomize=False).execute(updates, aggregation, ctx())
    attacked = ArgiopeTreeProtocol(fanouts=[5, 5], randomize=False,
        adversary=SkipDefense(fallback="fedavg"), attack_nodes=["level1:node0"]).execute(updates, aggregation, ctx())
    records = attacked.metadata["tree_records"]
    assert attacked.metadata["aggregator_attack"] == "SkipDefense"
    assert [r["node_id"] for r in records if r["metadata"]["malicious_internal_aggregator"]] == ["level1:node0"]
    for h, a in zip(honest.metadata["tree_records"][1:5], records[1:5]):
        assert h["output_digest"] == a["output_digest"]
    expected = FedAvg().aggregate(updates[:5]).digest()
    assert records[0]["output_digest"] == expected
    assert expected in records[-1]["child_digests"]
    assert attacked.metadata["logical_work"]["number_of_aggregation_invocations"] == 7
    # Attacking the root must replace the final result with the children's mean.
    root_attack = ArgiopeTreeProtocol(fanouts=[5, 5], randomize=False,
        adversary=SkipDefense(fallback="fedavg"), attack_nodes=["level2:node0"]).execute(updates, aggregation, ctx())
    parents = [Krum(num_byzantine=1).aggregate(updates[i:i+5]) for i in range(0, 25, 5)]
    assert root_attack.update.digest() == FedAvg().aggregate(parents).digest()


def test_invalid_ids_and_attack_configuration():
    with pytest.raises(ValueError, match="adversary"):
        ArgiopeTreeProtocol(fanouts=[5, 5], attack_nodes=["level1:node0"])
    with pytest.raises(ValueError, match="unknown attack"):
        ArgiopeTreeProtocol(fanouts=[5, 5], adversary=SkipDefense(), attack_nodes=["level9:node0"]).execute(source(), Krum(num_byzantine=1), ctx())
    updates = source()
    updates[1].participant_id = 0
    with pytest.raises(ValueError, match="participant IDs"):
        ArgiopeTreeProtocol(fanouts=[5, 5]).execute(updates, Krum(num_byzantine=1), ctx())


@pytest.mark.parametrize("name,reducer", [("krum", None), ("nnm", "median")])
def test_one_level_matches_flat_with_same_f_and_scaling(name, reducer):
    aggregation = build_aggregation(name, num_byzantine=2, server_lr=0.3, nnm_base_aggregation=reducer)
    inputs = source()
    tree = ArgiopeTreeProtocol(fanouts=[25], randomize=False, local_byzantine=[2])
    assert tree.execute(inputs, aggregation, ctx()).update.digest() == aggregation.aggregate(inputs).digest()


def test_reject_uncontrolled_rng_and_duplicate_leaf_ids():
    with pytest.raises(ValueError, match="seed"):
        build_tree([str(i) for i in range(25)], [5, 5], seed=None)
    with pytest.raises(ValueError, match="unique"):
        build_tree(["leaf:0"] * 25, [5, 5])


def test_perturbation_does_not_double_count_inherited_child_work():
    result = ArgiopeTreeProtocol(fanouts=[5, 5], adversary=PerturbOutput(scale=0.1),
        attack_nodes=["level2:node0"]).execute(source(), Krum(num_byzantine=1), ctx())
    assert result.metadata["logical_work"]["number_of_aggregation_invocations"] == 6
    assert result.metadata["logical_work"]["pairwise_distance_evaluations"] == 60
