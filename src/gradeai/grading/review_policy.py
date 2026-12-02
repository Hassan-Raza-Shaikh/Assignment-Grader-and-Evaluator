"""Human-review routing policy (spec §15).

Decides whether an answer x criterion evaluation can be auto-accepted or must be queued
for instructor review, returning the explicit list of triggered reasons.
"""

from __future__ import annotations

from typing import Any


def evaluate_review_triggers(
    calibrated_confidence: float,
    threshold: float = 0.70,
    ocr_confidence: float | None = None,
    ocr_min_confidence: float = 0.65,
    segmentation_uncertain: bool = False,
    answer_type: str = "theory",
    diagram_supported: bool = True,
    verifier_equivalent: bool | None = None,
    pred_score_frac: float | None = None,
    math_parse_failed: bool = False,
    is_ood: bool = False,
) -> dict[str, Any]:
    """Evaluate all safety and uncertainty triggers for human review."""
    reasons: list[str] = []

    if calibrated_confidence < threshold:
        reasons.append(
            f"low_confidence (conf={calibrated_confidence:.3f} < threshold={threshold:.3f})"
        )
    if ocr_confidence is not None and ocr_confidence < ocr_min_confidence:
        reasons.append(
            f"low_ocr_confidence (ocr={ocr_confidence:.3f} < min={ocr_min_confidence:.3f})"
        )
    if segmentation_uncertain:
        reasons.append("segmentation_uncertain")
    if answer_type == "diagram" and not diagram_supported:
        reasons.append("unsupported_diagram")
    if math_parse_failed:
        reasons.append("math_parse_failure")
    if verifier_equivalent is not None and pred_score_frac is not None:
        if verifier_equivalent is False and pred_score_frac >= 0.5:
            reasons.append("model_verifier_conflict (model >=50% but verifier failed)")
        elif verifier_equivalent is True and pred_score_frac == 0.0:
            reasons.append("model_verifier_conflict (model 0% but verifier passed)")
    if is_ood:
        reasons.append("ood_input")

    return {
        "review_required": len(reasons) > 0,
        "reasons": reasons,
    }
