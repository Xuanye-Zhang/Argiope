"""Allouah et al. (AISTATS 2023), Algorithm 2, and explicit F o NNM."""

import torch

from aggregation.base import AggregationFunction
from aggregation.distance import pairwise_squared_l2
from aggregation.trimmed_mean import TrimmedMean
from aggregation.work import aggregation_work, sum_work
from core.model_update import ModelUpdate


class NearestNeighborMixing:
    @torch.no_grad()
    def transform(self, updates, num_byzantine):
        n, f = len(updates), num_byzantine
        if type(f) is not int or f < 0 or 2 * f >= n:
            raise ValueError("NNM requires integer 0 <= f < n/2")
        distances, work = pairwise_squared_l2(updates)
        work.update(number_of_preprocessing_invocations=1)
        result = []
        for i, source in enumerate(updates):
            # Force self first, including when several inputs are identical.
            row = distances[i].clone()
            row[i] = -1
            indices = torch.argsort(row, stable=True)[:n-f].tolist()
            tensors = {}
            for name, reference in source.state_dict.items():
                accumulation_dtype = (torch.float32 if reference.dtype in
                                      (torch.float16, torch.bfloat16) else reference.dtype)
                total = torch.zeros_like(reference, dtype=accumulation_dtype)
                for j in indices:
                    total.add_(updates[j].state_dict[name].to(
                        device=reference.device, dtype=accumulation_dtype))
                tensors[name] = (total / (n-f)).to(dtype=reference.dtype)
            result.append(ModelUpdate(source.participant_id, source.round_id, tensors,
                                      source.num_samples, {
                "preprocessing": "nnm", "source_index": i,
                "neighbor_indices": indices, "num_byzantine": f,
            }))
        self.last_work = sum_work([work])
        return result


class NNMAggregation(AggregationFunction):
    def __init__(self, *, num_byzantine, base_aggregation, server_lr=1.0):
        if base_aggregation is None:
            raise ValueError("NNM requires an explicit final base_aggregation F")
        self.num_byzantine = num_byzantine
        self.base_aggregation = base_aggregation
        self.server_lr = server_lr
        self._validate_trimmed_mean_bound()

    def _validate_trimmed_mean_bound(self):
        if (isinstance(self.base_aggregation, TrimmedMean)
                and self.base_aggregation.num_byzantine != self.num_byzantine):
            raise ValueError("NNM and TrimmedMean must use the same node-local num_byzantine")

    def aggregate(self, updates):
        # Tree construction clones both stages with the same local f. Check again
        # at execution so later mutation cannot silently change the composition.
        self._validate_trimmed_mean_bound()
        transform = NearestNeighborMixing()
        mixed = transform.transform(updates, self.num_byzantine)
        result = self.base_aggregation.aggregate(mixed)
        work = sum_work([transform.last_work, aggregation_work(result, len(mixed))])
        if self.server_lr != 1.0:
            for value in result.state_dict.values():
                value.mul_(self.server_lr)
        result.metadata = {
            "aggregation": "nnm", "num_byzantine": self.num_byzantine,
            "base_aggregation": type(self.base_aggregation).__name__,
            "base_metadata": result.metadata,
            "neighbor_indices": [u.metadata["neighbor_indices"] for u in mixed],
            "server_lr": self.server_lr, "logical_work": work,
        }
        return result
