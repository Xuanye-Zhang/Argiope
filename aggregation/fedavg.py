"""FedAvg-compatible aggregation with explicit normalization semantics."""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from aggregation.base import AggregationFunction
from core.model_update import ModelUpdate


class FedAvg(AggregationFunction):
    """Aggregate matching model deltas by an unweighted arithmetic sum.

    The returned delta is ``server_lr / normalization_denominator`` times the
    sum.  With ``normalization_denominator=len(updates)`` this is usual equal
    FedAvg.  Passing the registered-client count reproduces this repository's
    historical FL update rule, which divides by all registered participants.
    """

    def __init__(self, *, normalization_denominator: Optional[int] = None,
                 server_lr: float = 1.0) -> None:
        if normalization_denominator is not None and normalization_denominator <= 0:
            raise ValueError("normalization_denominator must be positive")
        self.normalization_denominator = normalization_denominator
        self.server_lr = server_lr

    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelUpdate:
        if not updates:
            raise ValueError("FedAvg requires at least one update")
        reference_names = list(updates[0].state_dict)
        expected_names = set(reference_names)
        for update in updates[1:]:
            if set(update.state_dict) != expected_names:
                raise ValueError("all updates must contain the same tensors")

        denominator = self.normalization_denominator or len(updates)
        scale = self.server_lr / denominator
        result = {}
        for name in reference_names:
            reference = updates[0].state_dict[name]
            if not (reference.is_floating_point() or reference.is_complex()):
                raise TypeError(f"cannot average non-floating tensor {name}")
            total = torch.zeros_like(reference)
            for update in updates:
                value = update.state_dict[name]
                if value.shape != reference.shape or value.dtype != reference.dtype:
                    raise ValueError(f"incompatible tensor for {name}")
                total.add_(value.to(device=reference.device))
            result[name] = total.mul_(scale)

        return ModelUpdate(
            participant_id=None,
            round_id=updates[0].round_id,
            state_dict=result,
            num_samples=sum(update.num_samples for update in updates),
            metadata={
                "aggregation": "fedavg",
                "num_updates": len(updates),
                "normalization_denominator": denominator,
                "server_lr": self.server_lr,
            },
        )
