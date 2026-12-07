"""Sequential simulation of hierarchical robust aggregation."""

from copy import deepcopy
import time

import torch

from aggregation.krum import Krum, MultiKrum
from aggregation.nnm import NNMAggregation
from aggregation.trimmed_mean import TrimmedMean
from aggregation.work import aggregation_work, sum_work, COUNTERS
from argiope.tree import build_tree
from argiope.records import TreeAggregationRecord
from argiope.seeds import effective_tree_seed
from core.round_context import RoundContext
from protocol.base import AggregationProtocol, ProtocolResult
from security.thresholds import threshold_rule


def local_aggregation(aggregation, f, m):
    """Use an explicit local f, validating the reducer too; never infer faults."""
    result = deepcopy(aggregation)
    if hasattr(result, "server_lr"):
        result.server_lr = 1.0  # Apply server learning rate once, at the root.
    if hasattr(result, "normalization_denominator"):
        result.normalization_denominator = None  # Local equal-weight mean.
    if hasattr(result, "num_byzantine"):
        result.num_byzantine = f
    if isinstance(result, NNMAggregation):
        if 2 * f >= m:
            raise ValueError("local NNM requires f < m/2")
        result.base_aggregation = local_aggregation(result.base_aggregation, f, m)
    elif isinstance(result, Krum):
        if m < 2 * f + 3:
            raise ValueError("tree Krum requires m >= 2f+3; lower explicit local f")
        if isinstance(result, MultiKrum) and not 1 <= result.m <= m-f-2:
            raise ValueError("local MultiKrum m must be in [1, fanout-f-2]")
    elif isinstance(result, TrimmedMean) and m <= 2*f:
        raise ValueError("local trimmed mean requires m > 2f")
    return result


def _synchronize(updates):
    devices = {v.device for u in updates for v in u.state_dict.values() if v.is_cuda}
    for device in devices:
        torch.cuda.synchronize(device)


class ArgiopeTreeProtocol(AggregationProtocol):
    def __init__(self, *, fanouts, tree_seed=0, randomize=True,
                 local_byzantine=None, local_f_policy="threshold",
                 adversary=None, attack_nodes=(), tree_refresh="fixed"):
        self.fanouts = list(fanouts)
        self.tree_seed = tree_seed
        self.tree_refresh = tree_refresh
        effective_tree_seed(tree_seed, 0, tree_refresh)
        self.randomize = randomize
        self.local_byzantine = local_byzantine
        self.local_f_policy = local_f_policy
        self.adversary = adversary
        self.attack_nodes = set(attack_nodes or ())
        if self.attack_nodes and adversary is None:
            raise ValueError("argiope_attack_nodes requires an aggregator adversary")
        if adversary is not None and not self.attack_nodes:
            raise ValueError("Argiope adversary requires explicit argiope_attack_nodes")

    def _local_fs(self, aggregation):
        if self.local_byzantine is not None:
            fs = list(self.local_byzantine)
            if len(fs) != len(self.fanouts) or any(type(f) is not int or f < 0 for f in fs):
                raise ValueError("argiope_local_byzantine requires one nonnegative integer per level")
        elif self.local_f_policy == "threshold":
            if isinstance(aggregation, NNMAggregation):
                rule = threshold_rule("nnm")
            elif isinstance(aggregation, Krum):
                rule = threshold_rule("krum")
            else:
                raise ValueError("threshold policy only defined for Krum and NNM; set explicit local f")
            fs = [rule(m) for m in self.fanouts]
        else:
            raise ValueError("unknown argiope_local_f_policy; use threshold or explicit local f")
        return fs

    @torch.no_grad()
    def execute(self, updates, aggregation_fn, context):
        started = time.perf_counter()
        if len(updates) != context.clients_per_round:
            raise ValueError("leaf count must match RoundContext")
        if [u.participant_id for u in updates] != context.selected_client_ids:
            raise ValueError("ordered leaf participant IDs must match RoundContext")
        if any(u.round_id != context.round_id for u in updates):
            raise ValueError("all leaves must belong to this round")
        leaf_ids = [f"leaf:{u.participant_id}" for u in updates]
        seed = effective_tree_seed(self.tree_seed, context.round_id, self.tree_refresh)
        tree = build_tree(leaf_ids, self.fanouts, seed=seed, randomize=self.randomize)
        node_ids = {node.node_id for nodes in tree.levels for node in nodes}
        if self.attack_nodes - node_ids:
            raise ValueError(f"unknown attack node IDs: {self.attack_nodes - node_ids}")
        fs = self._local_fs(aggregation_fn)
        aggregations = [local_aggregation(aggregation_fn, f, m) for f, m in zip(fs, self.fanouts)]
        current = dict(zip(leaf_ids, updates))
        digests = {k: u.digest() for k, u in current.items()}
        ancestry = {k: int(u.metadata.get("malicious_leaf", False)) for k, u in current.items()}
        records, levels_work, level_wall, critical_work = [], [], [], []
        for nodes, aggregation, f in zip(tree.levels, aggregations, fs):
            parents, parent_digests, parent_ancestry, level_records = {}, {}, {}, []
            for node in nodes:
                children = [current[k] for k in node.child_ids]
                _synchronize(children)
                node_started = time.perf_counter()
                output = aggregation.aggregate(children)
                prescribed_work = aggregation_work(output, len(children))
                work = prescribed_work
                attacked = node.node_id in self.attack_nodes
                actual = type(aggregation).__name__
                attack_name = "none"
                if attacked:
                    node_context = RoundContext(context.round_id, list(range(len(children))),
                                                len(children), len(children), seed=seed)
                    proposal = self.adversary.manipulate(children, aggregation, output, node_context)
                    output, actual = proposal.update, proposal.actual_execution
                    attack_name = proposal.metadata.get("attack", type(self.adversary).__name__)
                    # Existing attack API computes an honest result first. Count both.
                    work = sum_work([prescribed_work, proposal.metadata.get("logical_work", {})])
                if node.level == len(tree.levels):
                    lr = getattr(aggregation_fn, "server_lr", 1.0)
                    for value in output.state_dict.values():
                        value.mul_(lr)
                _synchronize([output])
                elapsed = time.perf_counter() - node_started
                digest = output.digest()
                observed_leaves = sum(ancestry[k] for k in node.child_ids)
                record = TreeAggregationRecord(
                    context.round_id, node.level, node.node_id, list(node.child_ids),
                    [digests[k] for k in node.child_ids], len(children),
                    type(aggregation).__name__, f, digest, work, elapsed, {
                        "malicious_internal_aggregator": attacked,
                        "aggregator_attack": attack_name,
                        "actual_execution": actual,
                        "malicious_leaf_descendants": observed_leaves,
                        "symbolic_compromise": None,
                        "prescribed_logical_work": prescribed_work,
                        "output_metadata": output.metadata,
                    })
                records.append(record)
                level_records.append(record)
                parents[node.node_id] = output
                parent_digests[node.node_id] = digest
                parent_ancestry[node.node_id] = observed_leaves
            levels_work.append(sum_work(r.logical_work for r in level_records))
            # Componentwise maxima are a level-parallel work envelope.
            critical_work.append({k: max(r.logical_work.get(k, 0) for r in level_records)
                                  for k in COUNTERS})
            level_wall.append(max(r.wall_time for r in level_records))
            current, digests, ancestry = parents, parent_digests, parent_ancestry
        root = next(iter(current.values()))
        total = sum_work(levels_work)
        peak = {k: max(r.logical_work.get(k, 0) for r in records) for k in COUNTERS}
        return ProtocolResult(root, {
            "protocol_name": "argiope_tree", "aggregation_name": type(aggregation_fn).__name__,
            "round_id": context.round_id, "tree_seed": seed,
            "master_tree_seed": self.tree_seed, "effective_tree_seed": seed,
            "tree_refresh": self.tree_refresh,
            "tree_depth": len(tree.levels), "fanouts": self.fanouts,
            "leaf_count": len(updates), "num_submitted_updates": len(updates),
            "per_level_node_count": [len(nodes) for nodes in tree.levels],
            "malicious_leaf_count_per_level": [
                [r.metadata["malicious_leaf_descendants"] for r in records if r.level == i]
                for i in range(1, len(tree.levels) + 1)],
            "local_f_per_level": fs, "local_f_policy": (
                "explicit" if self.local_byzantine is not None else self.local_f_policy),
            "malicious_leaf_count": sum(bool(u.metadata.get("malicious_leaf")) for u in updates),
            "malicious_internal_aggregator_count": len(self.attack_nodes),
            "aggregator_attack": type(self.adversary).__name__ if self.adversary else "none",
            "attack_active": bool(self.attack_nodes),
            "attack_nodes": sorted(self.attack_nodes), "symbolic_compromise": None,
            "tree_topology": tree.to_dict(), "tree_records": [r.to_dict() for r in records],
            "logical_work": total, "per_level_work": levels_work,
            "peak_node_work": peak,
            "critical_path_work": {k: sum(level[k] for level in critical_work) for k in COUNTERS},
            "critical_path_wall_time": sum(level_wall),
            "sequential_simulator_wall_time": time.perf_counter() - started,
            "aggregation_wall_time_seconds": sum(r.wall_time for r in records),
            "accepted": True,
        })
