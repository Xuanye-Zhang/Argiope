"""Strict full trees: fanouts are ordered bottom-up, never rearranged."""

from dataclasses import dataclass, asdict
from math import prod
import random


def validate_fanouts(fanouts, leaf_count):
    if (not fanouts or any(type(m) is not int or m < 2 for m in fanouts)
            or prod(fanouts) != leaf_count):
        raise ValueError("fanouts must be integers >= 2 and product(fanouts) == leaf count")


@dataclass(frozen=True)
class TreeNode:
    level: int
    node_id: str
    child_ids: tuple[str, ...]


@dataclass(frozen=True)
class AggregationTree:
    fanouts: tuple[int, ...]
    seed: int
    randomize: bool
    leaf_ids: tuple[str, ...]
    levels: tuple[tuple[TreeNode, ...], ...]

    def to_dict(self):
        return asdict(self)


def build_tree(leaf_ids, fanouts, *, seed=0, randomize=True):
    if type(seed) is not int:
        raise ValueError("tree seed must be an explicit integer")
    leaf_ids = tuple(leaf_ids)
    validate_fanouts(fanouts, len(leaf_ids))
    if len(set(leaf_ids)) != len(leaf_ids):
        raise ValueError("leaf IDs must be unique")
    if any(not isinstance(k, str) for k in leaf_ids):
        raise ValueError("leaf IDs must be strings")
    if any(k.startswith("level") and ":node" in k for k in leaf_ids):
        raise ValueError("leaf IDs cannot use the reserved internal level*:node* namespace")
    rng = random.Random(seed)
    current, levels = list(leaf_ids), []
    for level, fanout in enumerate(fanouts, 1):
        if randomize:
            rng.shuffle(current)
        nodes = tuple(TreeNode(level, f"level{level}:node{i//fanout}",
                               tuple(current[i:i+fanout]))
                      for i in range(0, len(current), fanout))
        levels.append(nodes)
        current = [node.node_id for node in nodes]
    return AggregationTree(tuple(fanouts), seed, randomize, leaf_ids, tuple(levels))
