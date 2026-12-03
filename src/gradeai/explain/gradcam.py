"""Grad-CAM over the visual encoder's last convolutional block for image crops (spec §14.3)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def compute_gradcam(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    image_tensor: torch.Tensor,
    token_type_ids: torch.Tensor | None = None,
    target_class: int | None = None,
    ref_input_ids: torch.Tensor | None = None,
    ref_attention_mask: torch.Tensor | None = None,
    ref_token_type_ids: torch.Tensor | None = None,
) -> np.ndarray:
    """Compute normalized (H, W) Grad-CAM heatmap in [0, 1] for a single image crop (B=1)."""
    if model.visual_encoder is None:
        raise ValueError("Grad-CAM requires a multimodal model with visual_encoder enabled.")

    model.eval()
    device = next(model.parameters()).device
    ids = input_ids.to(device)
    mask = attention_mask.to(device)
    ttype = token_type_ids.to(device) if token_type_ids is not None else None
    r_ids = ref_input_ids.to(device) if ref_input_ids is not None else None
    r_mask = ref_attention_mask.to(device) if ref_attention_mask is not None else None
    r_ttype = ref_token_type_ids.to(device) if ref_token_type_ids is not None else None
    img = image_tensor.to(device)
    if img.dim() == 3:
        img = img.unsqueeze(0)
    img = img.clone().detach().requires_grad_(True)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    target_layer = model.visual_encoder.features[-1]

    def _fwd_hook(_mod, _inp, out):
        activations.append(out)
        out.register_hook(lambda g: gradients.append(g))

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    try:
        model.zero_grad()
        has_img = torch.tensor([True], dtype=torch.bool, device=device)
        logits = model(
            input_ids=ids,
            attention_mask=mask,
            token_type_ids=ttype,
            ref_input_ids=r_ids,
            ref_attention_mask=r_mask,
            ref_token_type_ids=r_ttype,
            images=img,
            has_image=has_img,
        )
        cls_idx = int(torch.argmax(logits, dim=-1).item()) if target_class is None else int(target_class)
        score = logits[0, cls_idx]
        score.backward()
    finally:
        h_fwd.remove()

    act = activations[0].detach()[0]   # (C, h, w)
    grad = gradients[0].detach()[0]    # (C, h, w)
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0))
    cam_up = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0),
        size=(img.shape[-2], img.shape[-1]),
        mode="bilinear",
        align_corners=False,
    ).squeeze()
    cam_np = cam_up.cpu().numpy()
    cam_max = float(cam_np.max())
    if cam_max > 0:
        cam_np = cam_np / cam_max
    return cam_np.astype(np.float32)


def save_gradcam_overlay(image_path: str | Path, cam: np.ndarray, out_path: str | Path) -> Path:
    """Blend a [0, 1] Grad-CAM heatmap over the original image crop and save to `out_path`."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        rgb = np.array(im.convert("RGB"))
    h, w = rgb.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = np.uint8(0.55 * rgb + 0.45 * heatmap_rgb)
    Image.fromarray(blended).save(out)
    return out
