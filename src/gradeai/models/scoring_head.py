"""Scoring head on the fused vector (DECISIONS D3).

- OrdinalHead: logits over K ordered score levels. Expected marks = sum(p_k * level_k) * max_marks.
- RegressionHead: sigmoid -> normalised score in [0, 1].
"""

from __future__ import annotations

import torch
import torch.nn as nn


def expected_marks(probs: torch.Tensor, max_marks: torch.Tensor) -> torch.Tensor:
    """Convert (B, K) class probabilities and (B,) max_marks into expected marks."""
    num_levels = probs.size(-1)
    levels = torch.linspace(0.0, 1.0, num_levels, device=probs.device, dtype=probs.dtype)
    expected_frac = torch.sum(probs * levels, dim=-1)
    return expected_frac * max_marks


class OrdinalHead(nn.Module):
    """MLP classification head predicting logits over K ordered score levels."""

    def __init__(self, in_dim: int, num_levels: int = 5, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_levels),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class RegressionHead(nn.Module):
    """MLP regression head predicting a normalised score in [0, 1]."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)
