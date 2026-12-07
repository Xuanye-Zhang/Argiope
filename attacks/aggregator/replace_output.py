from typing import Sequence

from aggregation.base import AggregationFunction
from core.aggregation_proposal import AggregationProposal
from core.model_update import ModelUpdate
from core.round_context import RoundContext
from .base import AggregatorAdversary


class ReplaceOutput(AggregatorAdversary):
    def __init__(self, source_client_id: int) -> None:
        self.source_client_id = source_client_id

    def manipulate(self, updates: Sequence[ModelUpdate],
                   prescribed_aggregation: AggregationFunction,
                   honest_result: ModelUpdate,
                   context: RoundContext) -> AggregationProposal:
        candidates = [u for u in updates if u.participant_id == self.source_client_id]
        if not candidates:
            raise ValueError(f"replacement client {self.source_client_id} is not present in the round")
        return AggregationProposal(
            proposer_id=self.source_client_id, round_id=context.round_id,
            update=candidates[0].clone(),
            prescribed_aggregation=type(prescribed_aggregation).__name__,
            actual_execution="replace_output",
            metadata={"attack": "replace_output", "source_client_id": self.source_client_id},
        )
