"""Aggregation functions for detached :class:`core.ModelUpdate` objects."""

from .base import AggregationFunction
from .fedavg import FedAvg
from .krum import Krum
from .krum import MultiKrum
from .median import CoordinateMedian
from .trimmed_mean import TrimmedMean
from .nnm import NearestNeighborMixing, NNMAggregation

__all__ = ["AggregationFunction", "FedAvg", "Krum", "MultiKrum",
           "CoordinateMedian", "TrimmedMean", "NearestNeighborMixing", "NNMAggregation"]
