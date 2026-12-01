"""Fusion of h_text and h_visual.

- ConcatFusion: [h_text; h_visual] -> Linear. The simple baseline.
- AttentionFusion: text attends over visual features. Ablation 3.
When an image is missing, use a learned 'no image' embedding so the model still runs (modality-removal test).

TODO (Phase 3).
"""
