"""Grounded feedback builder (CLAUDE.md rule 8, spec Module E).

Constructs readable feedback strictly from: criterion description, awarded marks/level,
deterministic verifier results, cited evidence spans/pages, and review reasons.
Never invents a deduction reason that is not present in the evaluation record.
"""

from __future__ import annotations

from typing import Any


def build_feedback(record: dict[str, Any]) -> str:
    """Turn a structured CriterionEvaluation dict into grounded, transparent feedback prose."""
    crit_id = record.get("rubric_criterion_id", "C1")
    crit_desc = record.get("rubric_criterion", "")
    ai_marks = float(record.get("ai_marks", 0.0))
    max_marks = float(record.get("max_marks", 0.0))
    level = record.get("score_level", 0)
    conf = float(record.get("confidence", 0.0))

    parts = [
        f"[{crit_id}] Proposed {ai_marks:.2f}/{max_marks:.2f} marks "
        f"(ordinal level {level}/4, calibrated confidence {conf:.2f}) for: {crit_desc}"
    ]

    page = record.get("page_number")
    excerpt = str(record.get("evidence_span") or "").strip()
    if excerpt:
        snippet = excerpt[:160] + ("..." if len(excerpt) > 160 else "")
        loc = f" (page {page})" if page is not None else ""
        parts.append(f"Cited submission evidence{loc}: \"{snippet}\"")
    elif page is not None:
        parts.append(f"Evidence located on page {page}.")

    verifier = record.get("verifier_result")
    if isinstance(verifier, dict) and verifier:
        detail = verifier.get("detail") or verifier.get("stderr") or ""
        if "equivalent" in verifier:
            eq = verifier["equivalent"]
            status = "PASSED" if eq is True else ("FAILED" if eq is False else "INCONCLUSIVE")
            parts.append(f"Deterministic math check: {status} ({detail}).")
        elif "passed_count" in verifier:
            parts.append(
                f"Code sandbox tests: {verifier['passed_count']}/{verifier.get('total_count', 0)} passed."
            )

    reasons = record.get("review_reasons") or []
    if reasons:
        parts.append("Flagged for instructor review due to: " + "; ".join(str(r) for r in reasons) + ".")

    return " ".join(parts)
