"""Coordinate-wise trimmed mean aggregation."""

from __future__ import annotations

from typing import Sequence

import torch

from aggregation.base import AggregationFunction
from core.model_update import ModelUpdate


class TrimmedMean(AggregationFunction):
    def __init__(self, *, num_byzantine: int, server_lr: float = 1.0) -> None:
        if num_byzantine < 0:
            raise ValueError("num_byzantine must be non-negative")
        self.num_byzantine = num_byzantine
        self.server_lr = server_lr

    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelUpdate:
        if not updates:
            raise ValueError("TrimmedMean requires at least one update")
        n = len(updates)
        if n <= 2 * self.num_byzantine:
            raise ValueError(f"TrimmedMean requires n > 2f; got n={n}, f={self.num_byzantine}")
        names = list(updates[0].state_dict)
        expected = set(names)
        for update in updates[1:]:
            if set(update.state_dict) != expected:
                raise ValueError("all updates must contain the same tensors")
        result = {}
        for name in names:
            reference = updates[0].state_dict[name]
            if not reference.is_floating_point():
                raise TypeError(f"cannot trim non-floating tensor {name}")
            if any(update.state_dict[name].shape != reference.shape or
                   update.state_dict[name].dtype != reference.dtype for update in updates):
                raise ValueError(f"incompatible tensor for {name}")
            values = torch.stack([update.state_dict[name] for update in updates])
            sorted_values = torch.sort(values, dim=0).values
            kept = sorted_values[self.num_byzantine:n - self.num_byzantine]
            result[name] = kept.mean(dim=0)
            if self.server_lr != 1.0:
                result[name].mul_(self.server_lr)
        return ModelUpdate(
            participant_id=None,
            round_id=updates[0].round_id,
            state_dict=result,
            num_samples=sum(update.num_samples for update in updates),
            metadata={"aggregation": "trimmed_mean", "num_updates": n,
                      "num_byzantine": self.num_byzantine, "server_lr": self.server_lr},
        )
