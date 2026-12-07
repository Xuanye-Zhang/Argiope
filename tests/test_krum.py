import pytest
import torch

from aggregation.krum import Krum
from core.model_update import ModelUpdate


def update(client_id, value):
    return ModelUpdate(
        participant_id=client_id,
        round_id=1,
        state_dict={"weight": torch.tensor([float(value)])},
        num_samples=1,
    )


def test_krum_selects_clustered_honest_update():
    updates = [update(0, 0.0), update(1, 0.1), update(2, -0.1),
               update(3, 0.05), update(4, 100.0), update(5, -100.0)]
    result = Krum(num_byzantine=2).aggregate(updates)
    assert result.participant_id in {0, 1, 2, 3}
    assert result.metadata["aggregation"] == "krum"
    assert result.metadata["num_byzantine"] == 2


def test_krum_rejects_invalid_client_to_fault_bound_ratio():
    with pytest.raises(ValueError, match="requires"):
        Krum(num_byzantine=2).aggregate([update(0, 0), update(1, 1), update(2, 2)])
