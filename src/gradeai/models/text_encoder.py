"""Text encoder: wraps a small pretrained transformer (MiniLM / TinyBERT).

Input: question, rubric criterion (+ reference answer if any), student answer, packed into one
sequence pair. Output: attention-masked mean-pooled vector h_text.
Config keys: model.text_encoder, model.max_length, model.freeze_backbone_layers (optional).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class TextEncoder(nn.Module):
    """Pretrained transformer encoder with masked mean pooling."""

    def __init__(self, model_name: str, freeze_backbone_layers: int = 0) -> None:
        super().__init__()
        self.model_name = model_name
        self.backbone = AutoModel.from_pretrained(model_name)
        self.output_dim = int(self.backbone.config.hidden_size)

        if freeze_backbone_layers > 0:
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

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None and getattr(self.backbone.config, "type_vocab_size", 0) > 1:
            kwargs["token_type_ids"] = token_type_ids

        hidden = self.backbone(**kwargs).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        summed = torch.sum(hidden * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts
