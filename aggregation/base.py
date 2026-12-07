from abc import ABC, abstractmethod
from typing import Sequence

from core.model_update import ModelUpdate


class AggregationFunction(ABC):
    """Pure aggregation of client deltas; protocol execution lives elsewhere."""

    @abstractmethod
    def aggregate(self, updates: Sequence[ModelUpdate]) -> ModelUpdate:
        raise NotImplementedError
