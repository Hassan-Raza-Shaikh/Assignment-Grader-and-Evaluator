"""Optimizer with separate learning rates for pretrained encoders and newly initialised layers.

Why: the fusion layer and scoring head start from random weights and need a large LR (1e-3), but
pushing pretrained transformer/CNN weights that hard destroys what they learned in pretraining.
Standard fine-tuning practice gives the pretrained backbone a small LR (around 2e-5).
If `train.backbone_lr` is not set, every trainable parameter uses `train.lr` (old behaviour).
"""

from __future__ import annotations

from typing import Any

import torch

BACKBONE_PREFIXES = ("text_encoder.backbone.", "visual_encoder.")


def build_optimizer(model: torch.nn.Module, train_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    lr = float(train_cfg["lr"])
    wd = float(train_cfg["weight_decay"])
    backbone_lr = train_cfg.get("backbone_lr")
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if backbone_lr is None:
        return torch.optim.AdamW([p for _, p in trainable], lr=lr, weight_decay=wd)
    backbone = [p for n, p in trainable if n.startswith(BACKBONE_PREFIXES)]
    rest = [p for n, p in trainable if not n.startswith(BACKBONE_PREFIXES)]
    groups = [{"params": rest, "lr": lr}]
    if backbone:
        groups.append({"params": backbone, "lr": float(backbone_lr)})
    return torch.optim.AdamW(groups, weight_decay=wd)
