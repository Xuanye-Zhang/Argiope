from typing import Sequence

from aggregation.base import AggregationFunction
from core.aggregation_proposal import AggregationProposal
from core.model_update import ModelUpdate
from core.round_context import RoundContext
from .base import AggregatorAdversary


class PerturbOutput(AggregatorAdversary):
    def __init__(self, scale: float, source_client_id: int | None = None) -> None:
        self.scale = scale
        self.source_client_id = source_client_id

    def manipulate(self, updates: Sequence[ModelUpdate],
                   prescribed_aggregation: AggregationFunction,
                   honest_result: ModelUpdate,
                   context: RoundContext) -> AggregationProposal:
        if self.source_client_id is None:
            source = updates[0]
        else:
            matches = [u for u in updates if u.participant_id == self.source_client_id]
            if not matches:
                raise ValueError(f"perturbation client {self.source_client_id} is not present in the round")
            source = matches[0]
        result = honest_result.clone()
        for name in result.state_dict:
            result.state_dict[name].add_(self.scale * source.state_dict[name])
        return AggregationProposal(
            proposer_id=source.participant_id, round_id=context.round_id,
            update=result, prescribed_aggregation=type(prescribed_aggregation).__name__,
            actual_execution="perturb_output",
            metadata={"attack": "perturb_output", "scale": self.scale,
                      "source_client_id": source.participant_id},
        )
