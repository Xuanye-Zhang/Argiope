"""Dependency-light construction, shared by training and standalone scripts."""

from aggregation.fedavg import FedAvg
from aggregation.krum import Krum, MultiKrum
from aggregation.median import CoordinateMedian
from aggregation.trimmed_mean import TrimmedMean
from aggregation.nnm import NNMAggregation


def build_aggregation(name, *, num_byzantine=0, server_lr=1.0,
                      normalization_denominator=None, multi_krum_m=None,
                      nnm_base_aggregation=None):
    name = name.lower()
    if name == "fedavg":
        return FedAvg(normalization_denominator=normalization_denominator, server_lr=server_lr)
    if name == "krum":
        return Krum(num_byzantine=num_byzantine, server_lr=server_lr)
    if name in ("median", "coordinate_median"):
        return CoordinateMedian(server_lr=server_lr)
    if name == "trimmed_mean":
        return TrimmedMean(num_byzantine=num_byzantine, server_lr=server_lr)
    if name in ("multi_krum", "multikrum"):
        if multi_krum_m is None:
            raise ValueError("aggregation_multi_krum_m is required for MultiKrum")
        return MultiKrum(num_byzantine=num_byzantine, m=multi_krum_m, server_lr=server_lr)
    if name == "nnm":
        if not nnm_base_aggregation or nnm_base_aggregation.lower() == "nnm":
            raise ValueError("nnm_base_aggregation F is required and cannot itself be nnm")
        # The reducer receives the same f as NNM. Tree execution replaces both
        # bounds recursively with the node-local f before aggregation.
        base = build_aggregation(nnm_base_aggregation, num_byzantine=num_byzantine,
                                 multi_krum_m=multi_krum_m)
        return NNMAggregation(num_byzantine=num_byzantine, base_aggregation=base,
                              server_lr=server_lr)
    raise ValueError(f"Unknown aggregation function: {name}")
