"""Paper-model local fault thresholds; these are not observed fault counts."""


def _validate(m, minimum):
    if type(m) is not int or m < minimum:
        raise ValueError(f"group size must be an integer >= {minimum}")


def krum_fault_threshold(group_size):
    _validate(group_size, 3)
    return (group_size - 3) // 2


def nnm_fault_threshold(group_size):
    _validate(group_size, 1)
    return (group_size - 1) // 2


def threshold_rule(name):
    if name.lower() == "krum":
        return krum_fault_threshold
    if name.lower() in ("nnm", "nnm-threshold", "nnm_threshold"):
        return nnm_fault_threshold
    raise ValueError(f"unknown symbolic threshold rule: {name}")
