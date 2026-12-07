"""Krum Byzantine-robust aggregation over model updates."""

from __future__ import annotations

from typing import Sequence

import torch

from aggregation.base import AggregationFunction
from core.model_update import ModelUpdate
from aggregation.distance import validate_updates, pairwise_squared_l2
from aggregation.work import sum_work


class Krum(AggregationFunction):
    """Select the update with the smallest score among nearest neighbors.

    For ``n`` updates and an assumed upper bound ``f`` on Byzantine updates,
    Krum scores each update by summing its distances to the closest
    ``n - f - 2`` other updates and returns the lowest-scoring update.  The
    caller must provide the Byzantine bound explicitly; it is not inferred
    from the client-attack count.
    """

    def __init__(self, *, num_byzantine: int, server_lr: float = 1.0) -> None:
        if num_byzantine < 0:
            raise ValueError("num_byzantine must be non-negative")
        self.num_byzantine = num_byzantine
        self.server_lr = server_lr

    @staticmethod
    def _validate_updates(updates: Sequence[ModelUpdate]) -> list[str]:
        return validate_updates(updates)

    @classmethod
    def _scores(cls, updates: Sequence[ModelUpdate], num_byzantine: int):
        cls._validate_updates(updates)
        n = len(updates)
        neighbors = n - num_byzantine - 2
        if neighbors < 1:
            raise ValueError(
                "Krum requires len(updates) - num_byzantine - 2 >= 1; "
                f"got n={n}, f={num_byzantine}")

        distances, _ = pairwise_squared_l2(updates)
        distances.fill_diagonal_(float("inf"))
        scores = torch.stack([
            torch.topk(distances[i], k=neighbors, largest=False).values.sum()
            for i in range(n)
        ])
        return scores, neighbors

    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelUpdate:
        score_tensor, neighbors = self._scores(updates, self.num_byzantine)
        n = len(updates)
        selected_index = int(torch.argmin(score_tensor).item())

        selected = updates[selected_index].clone()
        if self.server_lr != 1.0:
            for name in selected.state_dict:
                selected.state_dict[name].mul_(self.server_lr)
        selected.participant_id = updates[selected_index].participant_id
        selected.metadata.update({
            "aggregation": "krum",
            "num_updates": n,
            "num_byzantine": self.num_byzantine,
            "neighbors_considered": neighbors,
            "selected_index": selected_index,
            "selected_participant_id": updates[selected_index].participant_id,
            "krum_scores": [float(score.detach().cpu()) for score in score_tensor],
            "server_lr": self.server_lr,
            "theory_bound_satisfied": n >= 2 * self.num_byzantine + 3,
            "logical_work": self._work(updates),
        })
        return selected

    @staticmethod
    def _work(updates):
        n, d = len(updates), updates[0].num_tensor_elements
        return sum_work([{
            "pairwise_distance_evaluations": n * (n - 1) // 2,
            "distance_tensor_elements_processed": n * (n - 1) // 2 * d,
            "distance_invocations": 1, "distance_inputs_per_invocation": [n],
            "number_of_aggregation_invocations": 1,
            "number_of_inputs_per_invocation": [n],
        }])


class MultiKrum(Krum):
    """Select the paper's k lowest-scoring Krum candidates and average them."""

    def __init__(self, *, num_byzantine: int, m: int | None = None,
                 k: int | None = None, server_lr: float = 1.0) -> None:
        super().__init__(num_byzantine=num_byzantine, server_lr=server_lr)
        if (m is None) == (k is None):
            raise ValueError("provide exactly one of k or the legacy m alias")
        self.k = k if k is not None else m
        self.m = self.k  # Existing protocol and result metadata still read m.

    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelUpdate:
        scores, neighbors = self._scores(updates, self.num_byzantine)
        n = len(updates)
        if self.m < 1 or self.m > neighbors:
            raise ValueError(f"MultiKrum requires 1 <= m <= n-f-2; got m={self.m}, n={n}, f={self.num_byzantine}")
        selected_indices = torch.argsort(scores, stable=True)[:self.m].tolist()
        names = self._validate_updates(updates)
        result = {}
        for name in names:
            result[name] = torch.stack([
                updates[index].state_dict[name] for index in selected_indices
            ]).mean(dim=0)
            if self.server_lr != 1.0:
                result[name].mul_(self.server_lr)
        return ModelUpdate(
            participant_id=None,
            round_id=updates[0].round_id,
            state_dict=result,
            num_samples=sum(updates[index].num_samples for index in selected_indices),
            metadata={"aggregation": "multi_krum", "num_updates": n,
                      "num_byzantine": self.num_byzantine, "m": self.m,
                      "neighbors_considered": neighbors,
                      "selected_indices": selected_indices,
                      "selected_participant_ids": [updates[index].participant_id for index in selected_indices],
                      "server_lr": self.server_lr,
                      "logical_work": self._work(updates)},
        )
