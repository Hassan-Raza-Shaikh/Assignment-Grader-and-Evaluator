"""Loss functions (spec §12.3).

- cross_entropy: standard ordinal-as-classification loss.
- weighted_cross_entropy: balanced inverse-frequency class weights from the train split only (ablation 4).
- mse: mean squared error for the normalised regression head.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def compute_class_weights(train_levels, num_levels: int, max_weight: float = 10.0) -> torch.Tensor:
    """Compute balanced inverse-frequency weights from training-split levels only."""
    counts = np.bincount(np.asarray(train_levels, dtype=int), minlength=num_levels).astype(float)
    counts = np.maximum(counts, 1.0)
    raw = counts.sum() / (num_levels * counts)
    raw = np.clip(raw, 0.1, max_weight)
    raw = raw / raw.mean()
    return torch.tensor(raw, dtype=torch.float32)


def build_loss(
    loss_name: str,
    train_levels=None,
    num_levels: int = 5,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Build the configured training loss module."""
    if loss_name == "cross_entropy":
        return nn.CrossEntropyLoss()
    if loss_name == "weighted_cross_entropy":
        if train_levels is None:
            raise ValueError("train_levels is required for weighted_cross_entropy")
        weights = compute_class_weights(train_levels, num_levels).to(device)
        return nn.CrossEntropyLoss(weight=weights)
    if loss_name == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unknown loss '{loss_name}'")
