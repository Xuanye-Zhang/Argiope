from typing import Sequence

import torch

from core.model_update import ModelUpdate


def raw_mean(updates: Sequence[ModelUpdate], *, scale: float = 1.0) -> ModelUpdate:
    if not updates:
        raise ValueError("aggregator attack requires at least one update")
    names = list(updates[0].state_dict)
    result = {}
    for name in names:
        result[name] = torch.stack([u.state_dict[name] for u in updates]).mean(dim=0)
        if scale != 1.0:
            result[name].mul_(scale)
    return ModelUpdate(
        participant_id=None,
        round_id=updates[0].round_id,
        state_dict=result,
        num_samples=sum(u.num_samples for u in updates),
        metadata={"aggregation": "raw_mean"},
    )
