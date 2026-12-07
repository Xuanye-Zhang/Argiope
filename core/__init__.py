"""Core value objects shared by FL training, aggregation, and protocols."""

from .model_update import ModelUpdate
from .round_context import RoundContext
from .aggregation_proposal import AggregationProposal

__all__ = ["ModelUpdate", "RoundContext", "AggregationProposal"]
