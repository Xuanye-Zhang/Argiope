from abc import ABC

from typing import Sequence

from aggregation.base import AggregationFunction
from core.aggregation_proposal import AggregationProposal
from core.model_update import ModelUpdate
from core.round_context import RoundContext


class AggregatorAdversary(ABC):
    """Future extension point for attacks on an aggregation executor.

    Implementations may transform a protocol result, but this refactor does
    not install an adversary in the honest centralized execution path.
    """

    def manipulate(self, updates: Sequence[ModelUpdate],
                   prescribed_aggregation: AggregationFunction,
                   honest_result: ModelUpdate,
                   context: RoundContext) -> AggregationProposal:
        return AggregationProposal(
            proposer_id=None,
            round_id=context.round_id,
            update=honest_result.clone(),
            prescribed_aggregation=type(prescribed_aggregation).__name__,
            actual_execution=type(prescribed_aggregation).__name__,
        )
