"""Visual encoder: MobileNetV3-Small (torchvision, ImageNet weights) on answer crops.

Output: h_visual. Used only when model.use_image is true (ablation 2/3).
Do not claim general diagram understanding: evaluate on the documented subset only (spec §9.5).

TODO (Phase 3): implement VisualEncoder(nn.Module).
"""
