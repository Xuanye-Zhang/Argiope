"""Coordinate-wise median aggregation."""

from __future__ import annotations

from typing import Sequence

import torch

from aggregation.base import AggregationFunction
from core.model_update import ModelUpdate


class CoordinateMedian(AggregationFunction):
    def __init__(self, *, server_lr: float = 1.0) -> None:
        self.server_lr = server_lr

    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelUpdate:
        if not updates:
            raise ValueError("CoordinateMedian requires at least one update")
        names = list(updates[0].state_dict)
        expected = set(names)
        for update in updates[1:]:
            if set(update.state_dict) != expected:
                raise ValueError("all updates must contain the same tensors")
        result = {}
        for name in names:
            reference = updates[0].state_dict[name]
            if not reference.is_floating_point():
                raise TypeError(f"cannot median non-floating tensor {name}")
            values = [update.state_dict[name] for update in updates]
            if any(value.shape != reference.shape or value.dtype != reference.dtype
                   for value in values):
                raise ValueError(f"incompatible tensor for {name}")
            result[name] = torch.median(torch.stack(values), dim=0).values
            if self.server_lr != 1.0:
                result[name].mul_(self.server_lr)
        return ModelUpdate(
            participant_id=None,
            round_id=updates[0].round_id,
            state_dict=result,
            num_samples=sum(update.num_samples for update in updates),
            metadata={"aggregation": "coordinate_median", "num_updates": len(updates),
                      "server_lr": self.server_lr},
        )
