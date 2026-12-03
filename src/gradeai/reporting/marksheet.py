"""Consolidated Excel marksheet export (spec Module F).

Recomputes question and assignment totals strictly from stored criterion-level marks,
shows both AI-proposed and instructor-final marks, and states the rounding rule explicitly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd

ROUNDING_RULE = "Criterion marks rounded to 2 decimal places; totals summed directly from criterion marks."


def export_marksheet(rows: list[dict[str, Any]] | pd.DataFrame, out_path: str | Path) -> Path:
    """Write a multi-sheet Excel marksheet (`Summary` + `Criterion_Details`) to `out_path`."""
    df = pd.DataFrame(rows).copy()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        raise ValueError("Cannot export marksheet from empty evaluations.")

    df["ai_marks"] = df["ai_marks"].astype(float).round(2)
    df["final_marks"] = df["final_marks"].astype(float).round(2)
    df["max_marks"] = df["max_marks"].astype(float).round(2)

    q_pivot = (
        df.groupby(["student_identifier", "question_number"], as_index=False)
        .agg(final_q=("final_marks", "sum"), ai_q=("ai_marks", "sum"), max_q=("max_marks", "sum"))
    )

    student_totals = (
        df.groupby("student_identifier", as_index=False)
        .agg(
            ai_total=("ai_marks", "sum"),
            final_total=("final_marks", "sum"),
            max_total=("max_marks", "sum"),
            review_flagged=("review_required", "sum"),
        )
    )
    student_totals["ai_total"] = student_totals["ai_total"].round(2)
    student_totals["final_total"] = student_totals["final_total"].round(2)
    student_totals["max_total"] = student_totals["max_total"].round(2)

    wide_q = q_pivot.pivot(index="student_identifier", columns="question_number", values="final_q").fillna(0.0).round(2)
    wide_q.columns = [f"{c}_final" for c in wide_q.columns]
    summary_df = student_totals.merge(wide_q.reset_index(), on="student_identifier", how="left")

    wb = openpyxl.Workbook()
    ws_sum = wb.active
    ws_sum.title = "Summary"
    ws_sum.append(["Rounding rule:", ROUNDING_RULE])
    ws_sum.append([])
    ws_sum.append(list(summary_df.columns))
    header_fill = PatternFill(start_color="102A43", end_color="102A43", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws_sum[3]:
        cell.fill = header_fill
        cell.font = header_font

    for r in summary_df.itertuples(index=False, name=None):
        ws_sum.append(list(r))

    ws_det = wb.create_sheet("Criterion_Details")
    det_cols = [
        "student_identifier",
        "question_number",
        "criterion_id",
        "max_marks",
        "ai_marks",
        "final_marks",
        "score_level",
        "confidence",
        "review_required",
        "justification",
    ]
    det_cols = [c for c in det_cols if c in df.columns]
    ws_det.append(det_cols)
    for cell in ws_det[1]:
        cell.fill = header_fill
        cell.font = header_font
    for r in df[det_cols].itertuples(index=False, name=None):
        ws_det.append(list(r))

    wb.save(out)
    return out
