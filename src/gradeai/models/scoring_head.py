"""Scoring head on the fused vector.

- OrdinalHead: logits over K score levels (DECISIONS D3). Expected marks = sum(p_k * level_k) * max_marks.
- RegressionHead: sigmoid -> normalised score (optional comparison).

TODO (Phase 2).
"""
