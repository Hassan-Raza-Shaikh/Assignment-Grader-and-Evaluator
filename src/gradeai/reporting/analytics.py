"""Class-level analytics (spec Module F): averages, distributions, question stats, review queue."""

from __future__ import annotations

from typing import Any

import pandas as pd


def compute_class_analytics(evaluations: list[dict[str, Any]] | pd.DataFrame) -> dict[str, Any]:
    """Compute class totals, question-wise percentages, review queue size, and top flags."""
    df = pd.DataFrame(evaluations)
    if df.empty:
        return {
            "num_students": 0,
            "num_evaluations": 0,
            "review_queue_count": 0,
            "review_queue_pct": 0.0,
            "class_mean": 0.0,
            "class_std": 0.0,
            "student_totals": pd.DataFrame(),
            "question_summary": pd.DataFrame(),
            "top_review_reasons": {},
        }

    df["final_marks"] = df["final_marks"].astype(float)
    df["max_marks"] = df["max_marks"].astype(float)

    student_totals = (
        df.groupby("student_identifier", as_index=False)
        .agg(final_total=("final_marks", "sum"), max_total=("max_marks", "sum"))
    )
    student_totals["pct"] = (100.0 * student_totals["final_total"] / student_totals["max_total"].clip(lower=1e-6)).round(2)

    q_summary = (
        df.groupby("question_number", as_index=False)
        .agg(mean_marks=("final_marks", "mean"), max_marks=("max_marks", "mean"), flagged=("review_required", "sum"))
    )
    q_summary["mean_pct"] = (100.0 * q_summary["mean_marks"] / q_summary["max_marks"].clip(lower=1e-6)).round(2)

    reason_counts: dict[str, int] = {}
    for reasons in df.get("review_reasons", []):
        if isinstance(reasons, list):
            for r in reasons:
                key = str(r).split(" ")[0]
                reason_counts[key] = reason_counts.get(key, 0) + 1

    flagged_n = int(df["review_required"].sum())
    return {
        "num_students": int(len(student_totals)),
        "num_evaluations": int(len(df)),
        "review_queue_count": flagged_n,
        "review_queue_pct": round(100.0 * flagged_n / len(df), 2),
        "class_mean": round(float(student_totals["final_total"].mean()), 2),
        "class_std": round(float(student_totals["final_total"].std(ddof=1)) if len(student_totals) > 1 else 0.0, 2),
        "student_totals": student_totals,
        "question_summary": q_summary,
        "top_review_reasons": reason_counts,
    }
