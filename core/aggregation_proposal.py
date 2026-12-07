"""A result proposed by an aggregation executor."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from core.model_update import ModelUpdate


@dataclass
class AggregationProposal:
    proposer_id: Optional[int]
    round_id: int
    update: ModelUpdate
    prescribed_aggregation: str
    actual_execution: str
    metadata: Dict[str, Any] = field(default_factory=dict)
