from typing import Sequence

from aggregation.base import AggregationFunction
from core.aggregation_proposal import AggregationProposal
from core.model_update import ModelUpdate
from core.round_context import RoundContext
from ._utils import raw_mean
from .base import AggregatorAdversary


class SkipDefense(AggregatorAdversary):
    """Ignore the prescribed robust defense and return a raw update mean."""

    def __init__(self, *, fallback: str = "raw_mean",
                 normalization_denominator: int | None = None,
                 server_lr: float = 1.0) -> None:
        if fallback not in ("raw_mean", "fedavg"):
            raise ValueError("SkipDefense fallback must be raw_mean or fedavg")
        self.fallback = fallback
        self.normalization_denominator = normalization_denominator
        self.server_lr = server_lr

    def manipulate(self, updates: Sequence[ModelUpdate],
                   prescribed_aggregation: AggregationFunction,
                   honest_result: ModelUpdate,
                   context: RoundContext) -> AggregationProposal:
        # SkipDefense can model either the original raw-mean shortcut or a
        # malicious executor that substitutes the project's legacy FedAvg.
        if self.fallback == "fedavg":
            denominator = self.normalization_denominator or len(updates)
            scale = self.server_lr * len(updates) / denominator
            actual_execution = "FedAvg"
        else:
            scale = getattr(prescribed_aggregation, "server_lr", 1.0)
            denominator = getattr(prescribed_aggregation, "normalization_denominator", None)
            if denominator is not None:
                scale = scale * len(updates) / denominator
            actual_execution = "raw_mean"
        proposal = raw_mean(updates, scale=scale)
        proposal.metadata.update({"prescribed_aggregation": type(prescribed_aggregation).__name__,
                                  "actual_execution": actual_execution})
        return AggregationProposal(
            proposer_id=None, round_id=context.round_id, update=proposal,
            prescribed_aggregation=type(prescribed_aggregation).__name__,
            actual_execution=actual_execution,
            metadata={"attack": "skip_defense", "fallback": self.fallback,
                      "logical_work": {"number_of_aggregation_invocations": 1,
                                       "number_of_inputs_per_invocation": [len(updates)]}},
        )
