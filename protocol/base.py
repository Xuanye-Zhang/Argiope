from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Sequence

from aggregation.base import AggregationFunction
from core.model_update import ModelUpdate
from core.round_context import RoundContext


@dataclass
class ProtocolResult:
    update: ModelUpdate
    metadata: Dict[str, Any] = field(default_factory=dict)


class AggregationProtocol(ABC):
    @abstractmethod
    def execute(self, updates: Sequence[ModelUpdate],
                aggregation_fn: AggregationFunction,
                context: RoundContext) -> ProtocolResult:
        raise NotImplementedError
