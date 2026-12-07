import pytest
import torch

from aggregation.krum import MultiKrum
from aggregation.median import CoordinateMedian
from aggregation.trimmed_mean import TrimmedMean
from core.model_update import ModelUpdate


def make_update(client_id, values):
    return ModelUpdate(client_id, 1, {"layer": torch.tensor(values, dtype=torch.float32)}, 1)


def test_coordinate_median_is_coordinate_wise():
    result = CoordinateMedian().aggregate([
        make_update(0, [0, 100]), make_update(1, [1, 2]), make_update(2, [2, 3]),
    ])
    assert torch.equal(result.state_dict["layer"], torch.tensor([1., 3.]))


def test_trimmed_mean_removes_both_extremes():
    result = TrimmedMean(num_byzantine=1).aggregate([
        make_update(0, [-100, 0]), make_update(1, [0, 10]),
        make_update(2, [1, 11]), make_update(3, [1, 12]),
        make_update(4, [100, 100]),
    ])
    assert torch.allclose(result.state_dict["layer"], torch.tensor([2 / 3, 11.]))


def test_trimmed_mean_validates_fault_bound():
    with pytest.raises(ValueError, match="n > 2f"):
        TrimmedMean(num_byzantine=2).aggregate([make_update(i, [i]) for i in range(4)])


def test_multi_krum_selects_honest_cluster():
    updates = [make_update(0, [0]), make_update(1, [0.1]), make_update(2, [-0.1]),
               make_update(3, [0.05]), make_update(4, [100]), make_update(5, [-100])]
    result = MultiKrum(num_byzantine=2, m=2).aggregate(updates)
    assert set(result.metadata["selected_participant_ids"]).issubset({0, 1, 2, 3})
