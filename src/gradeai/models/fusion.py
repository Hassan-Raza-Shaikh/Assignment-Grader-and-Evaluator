"""Multimodal fusion of h_text and h_visual.

- ConcatFusion: [h_text; h_visual] -> Linear projection. Simple baseline (Ablation 2).
- AttentionFusion: text representation attends over visual spatial patches (Ablation 3).
When an image is missing (has_image=False or visual_feats=None), both modules substitute
a learned `no_image_emb` vector so the model degrades gracefully (modality-removal test).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class ConcatFusion(nn.Module):
    """Concatenate h_text with pooled h_visual (or learned no_image_emb when missing)."""

    def __init__(self, text_dim: int, visual_dim: int, out_dim: int | None = None, dropout: float = 0.1) -> None:
        super().__init__()
        self.out_dim = out_dim or text_dim
        self.no_image_emb = nn.Parameter(torch.zeros(1, visual_dim))
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(text_dim + visual_dim, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.GELU(),
        )

    def forward(
        self,
        h_text: torch.Tensor,
        h_visual: torch.Tensor | None = None,
        has_image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = h_text.size(0)
        fallback = self.no_image_emb.expand(batch_size, -1)
        if h_visual is None:
            vis = fallback
        elif has_image is not None:
            mask = has_image.view(batch_size, 1).to(h_visual.dtype)
            vis = mask * h_visual + (1.0 - mask) * fallback
        else:
            vis = h_visual
        return self.proj(torch.cat([h_text, vis], dim=-1))


class AttentionFusion(nn.Module):
    """Cross-attention fusion where h_text attends over visual spatial patches."""

    def __init__(
        self,
        text_dim: int,
        visual_dim: int,
        out_dim: int | None = None,
        attn_dim: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim or text_dim
        self.attn_dim = attn_dim
        self.no_image_emb = nn.Parameter(torch.zeros(1, 1, visual_dim))

        self.q_proj = nn.Linear(text_dim, attn_dim)
        self.k_proj = nn.Linear(visual_dim, attn_dim)
        self.v_proj = nn.Linear(visual_dim, attn_dim)
        self.out_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(text_dim + attn_dim, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.GELU(),
        )
        self.last_attn_weights: torch.Tensor | None = None

    def forward(
        self,
        h_text: torch.Tensor,
        h_visual_patches: torch.Tensor | None = None,
        has_image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = h_text.size(0)
        fallback = self.no_image_emb.expand(batch_size, 1, -1)

        if h_visual_patches is None:
            patches = fallback
        else:
            if h_visual_patches.dim() == 2:
                h_visual_patches = h_visual_patches.unsqueeze(1)
            if has_image is not None:
                mask = has_image.view(batch_size, 1, 1).to(h_visual_patches.dtype)
                patches = mask * h_visual_patches + (1.0 - mask) * fallback.expand_as(h_visual_patches)
            else:
                patches = h_visual_patches

        q = self.q_proj(h_text).unsqueeze(1)  # (B, 1, D)
        k = self.k_proj(patches)              # (B, N, D)
        v = self.v_proj(patches)              # (B, N, D)

        scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.attn_dim)  # (B, 1, N)
        weights = torch.softmax(scores, dim=-1)
        self.last_attn_weights = weights.squeeze(1).detach()
        attended = torch.bmm(weights, v).squeeze(1)  # (B, D)

        return self.out_proj(torch.cat([h_text, attended], dim=-1))
