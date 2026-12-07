"""Shared exact squared-L2 distances and transparent logical work counters."""

import torch
from core.model_update import ModelUpdate


def validate_updates(updates):
    if not updates or not updates[0].state_dict:
        raise ValueError("distance aggregation requires nonempty updates/tensors")
    names = list(updates[0].state_dict)
    for update in updates:
        if set(update.state_dict) != set(names):
            raise ValueError("all updates must contain the same tensors")
        for name in names:
            ref, value = updates[0].state_dict[name], update.state_dict[name]
            if not (value.is_floating_point() or value.is_complex()):
                raise TypeError(f"cannot compute distance for {name}")
            if value.shape != ref.shape or value.dtype != ref.dtype:
                raise ValueError(f"incompatible tensor for {name}")
    return names


@torch.no_grad()
def pairwise_squared_l2(
    updates: list[ModelUpdate], *, device: str | torch.device | None = None
) -> tuple[torch.Tensor, dict[str, int | list[int]]]:
    """Flatten once/input; compute each unordered, non-self pair once.

    Work counts coordinate differences, not bytes/FLOPs or two operand reads.
    Half precision accumulates in float32; doubles/complex values are preserved.
    By default arithmetic uses the first input's device. An explicit execution
    device permits CPU-resident updates with CUDA distance computation; dtype,
    pair order, differences, squares and accumulation are unchanged.
    """
    names = validate_updates(updates)
    device = updates[0].state_dict[names[0]].device if device is None else torch.device(device)
    dtype = torch.float32
    for value in updates[0].state_dict.values():
        dtype = torch.promote_types(dtype, value.dtype)
    # Each flattened update has shape [d], where d is the total model-delta size.
    vectors = [torch.cat([u.state_dict[k].detach().reshape(-1).to(
        device=device, dtype=dtype) for k in names]) for u in updates]
    if any(not torch.isfinite(v).all().item() for v in vectors):
        raise ValueError("distance inputs must be finite")
    n, d = len(updates), vectors[0].numel()
    # distances[i, j] is one scalar; the full pairwise matrix has shape [n, n].
    distances = torch.zeros((n, n), device=device, dtype=torch.float64)
    for i in range(n):
        for j in range(i + 1, n):
            delta = vectors[i] - vectors[j]
            value = delta.abs().square().sum(dtype=torch.float64)
            distances[i, j] = distances[j, i] = value
    if not torch.isfinite(distances).all().item():
        raise ValueError("nonfinite pairwise distance")
    return distances, {
        "pairwise_distance_evaluations": n * (n - 1) // 2,
        "distance_tensor_elements_processed": n * (n - 1) // 2 * d,
        "distance_invocations": 1,
        "distance_inputs_per_invocation": [n],
    }
