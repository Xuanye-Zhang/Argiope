"""Deterministic seeds used by the original coordinator and client workers."""

import random

import numpy as np
import torch


def seed_all(seed: int, deterministic: bool = False) -> None:
    """Seed Python, PyTorch, CUDA and NumPy in the historical call order."""
    from torch.backends import cudnn

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = deterministic
    cudnn.enabled = True
    cudnn.benchmark = not deterministic
    np.random.seed(seed)


def seed_client(seed: int) -> None:
    """Reseed one participant without changing the worker's CUDA settings."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
