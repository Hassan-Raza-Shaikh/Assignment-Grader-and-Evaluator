"""Visual encoder: MobileNetV3-Small (torchvision) on answer/diagram crops.

Uses only the convolutional features backbone (~0.93M params) instead of the 1000-class
ImageNet classifier head so the full multimodal model stays within the <= 25M param budget.
Do not claim general diagram understanding: evaluate on the documented subset only (spec §9.5).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess_pil_image(img: Image.Image, image_size: int = 224) -> torch.Tensor:
    """Shared deterministic image preprocessing for both training/eval and the Streamlit app."""
    resized = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    normed = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normed.copy())


def load_image_tensor(path: str | Path, image_size: int = 224) -> torch.Tensor:
    """Load an image file as a normalized (3, H, W) tensor."""
    with Image.open(path) as img:
        return preprocess_pil_image(img, image_size=image_size)


def _import_mobilenet_v3_small():
    """Import mobilenet_v3_small even if torchvision's C++ _C extension is blocked on Windows."""
    if sys.modules.get("torchvision") is not None:
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        return mobilenet_v3_small, MobileNet_V3_Small_Weights

    # Temporarily expose torchvision.models pure-Python submodules without running torchvision/__init__.py
    spec = importlib.util.find_spec("torchvision")
    if spec is None or not spec.submodule_search_locations:
        # Look up sibling site-packages directory via torch.__file__
        tv_dir = Path(torch.__file__).resolve().parents[1] / "torchvision"
    else:
        tv_dir = Path(next(iter(spec.submodule_search_locations)))

    pkg = types.ModuleType("torchvision")
    pkg.__path__ = [str(tv_dir)]
    sys.modules["torchvision"] = pkg
    try:
        from torchvision.models.mobilenetv3 import MobileNet_V3_Small_Weights, mobilenet_v3_small
        return mobilenet_v3_small, MobileNet_V3_Small_Weights
    finally:
        for k in [m for m in list(sys.modules) if m == "torchvision" or m.startswith("torchvision.")]:
            sys.modules.pop(k, None)
        sys.modules["torchvision"] = None  # type: ignore[assignment]


class VisualEncoder(nn.Module):
    """Lightweight MobileNetV3-Small visual backbone exposing pooled and spatial features."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        mobilenet_v3_small, MobileNet_V3_Small_Weights = _import_mobilenet_v3_small()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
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
