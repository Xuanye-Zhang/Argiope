"""An explicit, detached model-delta exchanged by FL components."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

import torch


@dataclass
class ModelUpdate:
    """A delta relative to a global model, rather than a model state.

    ``state_dict`` retains the historical project name for compatibility with
    PyTorch state dictionaries, but every stored tensor is a *delta*.  Tensors
    are detached on construction so an update never owns a training graph.
    """

    participant_id: Optional[int]
    round_id: int
    state_dict: Dict[str, torch.Tensor]
    num_samples: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.state_dict = {
            name: tensor.detach() for name, tensor in self.state_dict.items()
        }

    @property
    def tensors(self) -> Dict[str, torch.Tensor]:
        """Alias that makes delta semantics clearer at call sites."""
        return self.state_dict

    def clone(self, *, device: Optional[Union[str, torch.device]] = None) -> "ModelUpdate":
        """Return an independent update, optionally moved to ``device``."""
        return ModelUpdate(
            participant_id=self.participant_id,
            round_id=self.round_id,
            state_dict={
                name: value.detach().clone().to(device=device)
                if device is not None else value.detach().clone()
                for name, value in self.state_dict.items()
            },
            num_samples=self.num_samples,
            metadata=dict(self.metadata),
        )

    def to(self, device: Union[str, torch.device]) -> "ModelUpdate":
        """Move a cloned update, leaving the original unchanged."""
        return self.clone(device=device)

    def digest(self, algorithm: str = "sha256") -> str:
        """Deterministic content digest for future records/verification.

        This is intentionally only a digest; it provides no authenticity or
        signing semantics.  Names, dtype, shape, and bytes are all included.
        """
        hasher = hashlib.new(algorithm)
        for name in sorted(self.state_dict):
            tensor = self.state_dict[name].detach().cpu().contiguous()
            hasher.update(name.encode("utf-8"))
            hasher.update(str(tensor.dtype).encode("ascii"))
            hasher.update(repr(tuple(tensor.shape)).encode("ascii"))
            hasher.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        return hasher.hexdigest()

    @property
    def num_tensor_elements(self) -> int:
        return sum(value.numel() for value in self.state_dict.values())
