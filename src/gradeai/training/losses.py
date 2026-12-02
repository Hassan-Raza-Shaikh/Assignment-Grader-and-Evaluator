"""Loss functions (spec §12.3).

- cross_entropy: standard ordinal-as-classification loss.
- weighted_cross_entropy: inverse-frequency class weights computed on the train split only (ablation 4).
- mse: mean squared error for the normalised regression head.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def compute_class_weights(train_levels, num_levels: int) -> torch.Tensor:
    """Compute smoothed inverse-frequency weights from training-split levels only."""
    counts = np.bincount(np.asarray(train_levels, dtype=int), minlength=num_levels).astype(float)
    # Clamp zero counts to 1 to avoid division by zero; square-root dampening prevents extreme gradients.
    counts = np.maximum(counts, 1.0)
    raw = (counts.sum() / (num_levels * counts)) ** 0.5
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
