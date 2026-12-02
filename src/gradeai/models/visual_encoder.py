"""Visual encoder: MobileNetV3-Small (torchvision) on answer/diagram crops.

Uses only the convolutional features backbone (~0.93M params) instead of the 1000-class
ImageNet classifier head so the full multimodal model stays within the <= 25M param budget.
Do not claim general diagram understanding: evaluate on the documented subset only (spec §9.5).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_image_transform(image_size: int = 224) -> transforms.Compose:
    """Shared deterministic image preprocessing for both training/eval and the Streamlit app."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_image_tensor(path: str | Path, image_size: int = 224) -> torch.Tensor:
    """Load an image file as a normalized (3, H, W) tensor."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return build_image_transform(image_size)(rgb)


class VisualEncoder(nn.Module):
    """Lightweight MobileNetV3-Small visual backbone exposing pooled and spatial features."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.output_dim = 576

    def forward_feature_map(self, images: torch.Tensor) -> torch.Tensor:
        """Return (B, 576, H', W') spatial feature map (useful for Grad-CAM and attention)."""
        return self.features(images)

    def forward_spatial(self, images: torch.Tensor) -> torch.Tensor:
        """Return (B, H'*W', 576) sequence of spatial visual patch embeddings."""
        fmap = self.forward_feature_map(images)
        b, c, h, w = fmap.shape
        return fmap.view(b, c, h * w).transpose(1, 2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return globally pooled (B, 576) visual embedding vector h_visual."""
        fmap = self.forward_feature_map(images)
        return self.pool(fmap).flatten(1)
