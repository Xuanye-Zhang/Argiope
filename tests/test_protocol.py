import torch

from aggregation.fedavg import FedAvg
from core.model_update import ModelUpdate
from core.round_context import RoundContext
from protocol.centralized import CentralizedProtocol


def test_centralized_protocol_matches_fedavg():
    updates = [
        ModelUpdate(1, 2, {"layer": torch.tensor([2.0])}, 1),
        ModelUpdate(2, 2, {"layer": torch.tensor([4.0])}, 1),
    ]
    aggregation = FedAvg()
    context = RoundContext(2, [1, 2], num_clients_total=4, clients_per_round=2)
    direct = aggregation.aggregate(updates)
    result = CentralizedProtocol().execute(updates, aggregation, context)
    assert torch.equal(result.update.state_dict["layer"], direct.state_dict["layer"])
    assert result.metadata["num_updates_processed"] == 2
