import torch
import pytest

from aggregation.median import CoordinateMedian
from attacks.aggregator import PerturbOutput, ReplaceOutput, SkipDefense
from core.model_update import ModelUpdate
from core.round_context import RoundContext


def updates():
    return [
        ModelUpdate(0, 1, {"x": torch.tensor([0.])}, 1),
        ModelUpdate(1, 1, {"x": torch.tensor([1.])}, 1),
        ModelUpdate(2, 1, {"x": torch.tensor([100.])}, 1),
    ]


def context():
    return RoundContext(1, [0, 1, 2], 3, 3)


def test_skip_defense_differs_from_median():
    us = updates()
    honest = CoordinateMedian().aggregate(us)
    proposal = SkipDefense().manipulate(us, CoordinateMedian(), honest, context())
    assert proposal.actual_execution == "raw_mean"
    assert not torch.equal(proposal.update.state_dict["x"], honest.state_dict["x"])


def test_skip_defense_can_substitute_legacy_fedavg():
    us = updates()
    honest = CoordinateMedian().aggregate(us)
    proposal = SkipDefense(
        fallback="fedavg", normalization_denominator=6, server_lr=1.0
    ).manipulate(us, CoordinateMedian(), honest, context())
    # Legacy FedAvg is sum / total_clients = 101 / 6 here.
    assert torch.allclose(proposal.update.state_dict["x"], torch.tensor([101 / 6]))
    assert proposal.actual_execution == "FedAvg"


def test_replace_output_requires_explicit_present_client():
    us = updates()
    honest = CoordinateMedian().aggregate(us)
    proposal = ReplaceOutput(2).manipulate(us, CoordinateMedian(), honest, context())
    assert torch.equal(proposal.update.state_dict["x"], torch.tensor([100.]))
    with pytest.raises(ValueError, match="not present"):
        ReplaceOutput(9).manipulate(us, CoordinateMedian(), honest, context())


def test_perturb_output_is_deterministic():
    us = updates()
    honest = CoordinateMedian().aggregate(us)
    attack = PerturbOutput(0.5, source_client_id=1)
    p1 = attack.manipulate(us, CoordinateMedian(), honest, context())
    p2 = attack.manipulate(us, CoordinateMedian(), honest, context())
    assert torch.equal(p1.update.state_dict["x"], p2.update.state_dict["x"])
    assert not torch.equal(p1.update.state_dict["x"], honest.state_dict["x"])
