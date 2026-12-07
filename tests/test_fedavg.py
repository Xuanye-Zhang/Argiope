import torch

from aggregation.fedavg import FedAvg
from core.model_update import ModelUpdate


def make_update(client_id, values):
    return ModelUpdate(client_id, 1, {"weight": torch.tensor(values)}, 4)


def test_fedavg_equal_average():
    result = FedAvg().aggregate([
        make_update(1, [1.0, 4.0]),
        make_update(2, [4.0, 7.0]),
        make_update(3, [7.0, 10.0]),
    ])
    assert torch.allclose(result.state_dict["weight"], torch.tensor([4.0, 7.0]))
    assert result.num_samples == 12


def test_fedavg_matches_legacy_accumulator_scale():
    updates = [make_update(1, [1.0, -2.0]), make_update(2, [3.0, 4.0])]
    # This mirrors the old ``accumulate_weights`` + ``update_global_model``
    # tensor path with differential privacy disabled.
    old_accumulator = torch.zeros(2)
    for update in updates:
        old_accumulator.add_(update.state_dict["weight"])
    old_result = (10.0 / 100.0) * old_accumulator

    new_result = FedAvg(normalization_denominator=100, server_lr=10).aggregate(updates)
    assert torch.allclose(new_result.state_dict["weight"], old_result)
