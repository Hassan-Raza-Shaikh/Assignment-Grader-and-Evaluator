"""Text encoder: wraps a small pretrained transformer (MiniLM / TinyBERT).

Supports two encoding modes:
- cross_encoder: packs (question + criterion + reference, student_answer) into one sequence -> (B, D).
- siamese (DECISIONS D6): encodes prompt/reference (h_ref) and student answer (h_ans) separately
  and returns [h_ref, h_ans, |h_ref - h_ans|, h_ref * h_ans, cos(h_ref, h_ans)] -> (B, 4*D + 1).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class TextEncoder(nn.Module):
    """Pretrained transformer encoder with masked mean pooling."""

    def __init__(
        self,
        model_name: str,
        freeze_backbone_layers: int = 0,
        freeze_backbone: bool = False,
        encoding_mode: str = "cross_encoder",
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.encoding_mode = encoding_mode
        self.backbone = AutoModel.from_pretrained(model_name)
        self.hidden_size = int(self.backbone.config.hidden_size)
        self.output_dim = (4 * self.hidden_size + 1) if encoding_mode == "siamese" else self.hidden_size

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif freeze_backbone_layers > 0:
            self._freeze_bottom_layers(freeze_backbone_layers)

    def _freeze_bottom_layers(self, num_layers: int) -> None:
        if hasattr(self.backbone, "embeddings"):
            for p in self.backbone.embeddings.parameters():
                p.requires_grad = False
        layers = getattr(getattr(self.backbone, "encoder", None), "layer", None)
        if layers is not None:
            for layer in layers[:num_layers]:
                for p in layer.parameters():
                    p.requires_grad = False

    def encode_one(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode one tokenized sequence into an L2-normalized mean-pooled vector (B, D)."""
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and getattr(self.backbone.config, "type_vocab_size", 0) > 1:
            kwargs["token_type_ids"] = token_type_ids

        hidden = self.backbone(**kwargs).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = torch.sum(hidden * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        if self.encoding_mode == "siamese":
            return F.normalize(pooled, dim=-1)
        return pooled

    def combine_siamese(self, h_ref: torch.Tensor, h_ans: torch.Tensor) -> torch.Tensor:
        """Combine normalized reference and student vectors into comparison features (B, 4*D + 1)."""
        cos_sim = torch.sum(h_ref * h_ans, dim=-1, keepdim=True)
        return torch.cat([h_ref, h_ans, torch.abs(h_ref - h_ans), h_ref * h_ans, cos_sim], dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        ref_input_ids: torch.Tensor | None = None,
        ref_attention_mask: torch.Tensor | None = None,
        ref_token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_main = self.encode_one(input_ids, attention_mask, token_type_ids)
        if self.encoding_mode != "siamese":
            return h_main
        if ref_input_ids is None or ref_attention_mask is None:
            return self.combine_siamese(h_main, h_main)
        h_ref = self.encode_one(ref_input_ids, ref_attention_mask, ref_token_type_ids)
        return self.combine_siamese(h_ref, h_main)
