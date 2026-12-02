"""GraderModel: TextEncoder [+ VisualEncoder + Fusion] + ScoringHead.

This is the single trained scorer used by both experiments and the prototype app.
Provides build_model(cfg) and save/load helpers storing config.yaml next to weights.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

from gradeai.models.fusion import AttentionFusion, ConcatFusion
from gradeai.models.scoring_head import OrdinalHead, RegressionHead
from gradeai.models.text_encoder import TextEncoder
from gradeai.models.visual_encoder import VisualEncoder


class GraderModel(nn.Module):
    """End-to-end rubric-aware multimodal grading model."""

    def __init__(
        self,
        text_encoder: TextEncoder,
        head: nn.Module,
        head_type: str = "ordinal",
        visual_encoder: VisualEncoder | None = None,
        fusion: nn.Module | None = None,
        fusion_type: str = "concat",
    ) -> None:
        super().__init__()
        self.text_encoder = text_encoder
        self.visual_encoder = visual_encoder
        self.fusion = fusion
        self.fusion_type = fusion_type
        self.head = head
        self.head_type = head_type

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        has_image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_text = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        if self.visual_encoder is None or self.fusion is None:
            h_fused = h_text
        else:
            if images is None:
                h_vis = None
            elif self.fusion_type == "attention":
                h_vis = self.visual_encoder.forward_spatial(images)
            else:
                h_vis = self.visual_encoder(images)
            h_fused = self.fusion(h_text, h_vis, has_image=has_image)

        return self.head(h_fused)


def build_model(cfg: dict[str, Any]) -> GraderModel:
    """Construct GraderModel from a resolved experiment configuration dictionary."""
    mcfg = cfg["model"]
    text_encoder = TextEncoder(
        model_name=mcfg["text_encoder"],
        freeze_backbone_layers=int(mcfg.get("freeze_backbone_layers", 0)),
    )

    use_image = bool(mcfg.get("use_image", False))
    dropout = float(mcfg.get("dropout", 0.1))
    visual_encoder: VisualEncoder | None = None
    fusion: nn.Module | None = None
    fusion_type = str(mcfg.get("fusion", "concat"))
    head_in_dim = text_encoder.output_dim

    if use_image:
        visual_encoder = VisualEncoder(pretrained=bool(mcfg.get("visual_pretrained", True)))
        if fusion_type == "concat":
            fusion = ConcatFusion(
                text_dim=text_encoder.output_dim,
                visual_dim=visual_encoder.output_dim,
                out_dim=text_encoder.output_dim,
                dropout=dropout,
            )
        elif fusion_type == "attention":
            fusion = AttentionFusion(
                text_dim=text_encoder.output_dim,
                visual_dim=visual_encoder.output_dim,
                out_dim=text_encoder.output_dim,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown fusion type '{fusion_type}'")
        head_in_dim = fusion.out_dim

    head_type = str(mcfg.get("head", "ordinal"))
    num_levels = int(cfg["data"]["num_levels"])
    hidden_dim = int(mcfg.get("head_hidden_dim", 128))

    if head_type == "ordinal":
        head: nn.Module = OrdinalHead(
            in_dim=head_in_dim,
            num_levels=num_levels,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
    elif head_type == "regression":
        head = RegressionHead(
            in_dim=head_in_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown head type '{head_type}'")

    return GraderModel(
        text_encoder=text_encoder,
        head=head,
        head_type=head_type,
        visual_encoder=visual_encoder,
        fusion=fusion,
        fusion_type=fusion_type,
    )


def save_checkpoint(model: GraderModel, cfg: dict[str, Any], run_dir: str | Path) -> Path:
    """Save model weights and resolved config.yaml into `run_dir`."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    with open(run_path / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    ckpt_path = run_path / "model.pt"
    torch.save(model.state_dict(), ckpt_path)
    return ckpt_path


def load_checkpoint(run_dir: str | Path, device: str | torch.device = "cpu") -> tuple[GraderModel, dict[str, Any]]:
    """Load resolved config.yaml and model weights from `run_dir`."""
    run_path = Path(run_dir)
    with open(run_path / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # When loading trained weights, avoid re-downloading ImageNet weights if offline.
    cfg_build = {**cfg, "model": {**cfg["model"], "visual_pretrained": False}}
    model = build_model(cfg_build)
    state = torch.load(run_path / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, cfg
