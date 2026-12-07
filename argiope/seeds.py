"""Stable local tree seeds; no global RNG or process-dependent hash()."""

import hashlib


def effective_tree_seed(master_seed, round_id, refresh="fixed"):
    if type(master_seed) is not int or type(round_id) is not int or round_id < 0:
        raise ValueError("master tree seed and nonnegative round ID must be integers")
    if refresh == "fixed":
        return master_seed
    if refresh != "per_round":
        raise ValueError("argiope_tree_refresh must be fixed or per_round")
    digest = hashlib.sha256(f"{master_seed}:{round_id}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)
