import torch

from aggregation.median import CoordinateMedian
from attacks.aggregator import SkipDefense
from core.model_update import ModelUpdate
from core.round_context import RoundContext
from protocol.byzantine_no_verify import ByzantineNoVerifyProtocol
from protocol.full_verify import FullVerifyProtocol


def make_updates():
    return [
        ModelUpdate(0, 1, {"x": torch.tensor([0.])}, 1),
        ModelUpdate(1, 1, {"x": torch.tensor([1.])}, 1),
        ModelUpdate(2, 1, {"x": torch.tensor([100.])}, 1),
    ]


def make_context():
    return RoundContext(1, [0, 1, 2], 3, 3, num_validators=20)


def test_byzantine_no_verify_accepts_malicious_proposal():
    updates = make_updates()
    result = ByzantineNoVerifyProtocol(SkipDefense()).execute(
        updates, CoordinateMedian(), make_context())
    assert result.metadata["accepted"] is True
    assert result.metadata["verification_count"] == 0
    assert result.metadata["aggregator_attack"] == "skip_defense"
    assert torch.equal(result.update.state_dict["x"], torch.tensor([101 / 3]))


def test_full_verify_recovers_canonical_result_and_accounts_work():
    updates = make_updates()
    result = FullVerifyProtocol(
        num_validators=20, adversary=SkipDefense()).execute(
            updates, CoordinateMedian(), make_context())
    assert result.metadata["proposal_matches_expected"] is False
    assert result.metadata["attack_detected"] is True
    assert result.metadata["fallback_used"] is True
    assert torch.equal(result.update.state_dict["x"], torch.tensor([1.]))
    assert result.metadata["per_validator_processed_updates"] == 3
    assert result.metadata["total_verification_processed_updates"] == 60
    assert result.metadata["per_validator_processed_elements"] == 3
    assert result.metadata["total_verification_processed_elements"] == 60


def test_full_verify_honest_case_has_no_fallback():
    result = FullVerifyProtocol(num_validators=20).execute(
        make_updates(), CoordinateMedian(), make_context())
    assert result.metadata["proposal_matches_expected"] is True
    assert result.metadata["attack_detected"] is False
    assert result.metadata["fallback_used"] is False
