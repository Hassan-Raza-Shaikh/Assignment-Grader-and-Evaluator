"""Seeding for reproducible runs (course requirement: fixed seeds, >= 3 per ablation)."""

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and (if installed) PyTorch.

    deterministic=True asks cuDNN for deterministic kernels. It is slower, but repeated runs with the
    same seed then give the same numbers, which the viva and the report rely on.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
