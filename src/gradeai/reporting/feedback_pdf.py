"""Per-student feedback PDF export via ReportLab (spec Module F)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def export_student_feedback_pdf(
    student_identifier: str,
    assignment_title: str,
    evaluations: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Generate a per-student feedback PDF summarizing criterion marks, evidence, and notes."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    body = ParagraphStyle("FBBody", parent=styles["Normal"], fontSize=9.2, leading=12.5)
    small = ParagraphStyle("FBSmall", parent=styles["Normal"], fontSize=8.3, leading=11.0)

    total_final = round(sum(float(e["final_marks"]) for e in evaluations), 2)
    total_ai = round(sum(float(e["ai_marks"]) for e in evaluations), 2)
    total_max = round(sum(float(e["max_marks"]) for e in evaluations), 2)

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=16 * mm, bottomMargin=16 * mm)
    story = [
        Paragraph(f"<b>Classify Student Feedback Report</b>", styles["Title"]),
        Paragraph(
            f"<b>Assignment:</b> {assignment_title} &nbsp;|&nbsp; <b>Student:</b> {student_identifier}<br/>"
            f"<b>Final Total:</b> {total_final:.2f} / {total_max:.2f} &nbsp;(AI Proposed: {total_ai:.2f})",
            body,
        ),
        Spacer(1, 8),
    ]

    rows = [[
        Paragraph("<b>Q / Crit</b>", small),
        Paragraph("<b>Final / Max</b>", small),
        Paragraph("<b>Conf</b>", small),
        Paragraph("<b>Grounded Feedback & Evidence</b>", small),
    ]]
    for ev in evaluations:
        q_crit = f"{ev['question_number']} ({ev['criterion_id']})"
        marks_str = f"{float(ev['final_marks']):.2f} / {float(ev['max_marks']):.2f}"
        if abs(float(ev["final_marks"]) - float(ev["ai_marks"])) > 1e-4:
            marks_str += f"<br/><font color='#64748B'>AI: {float(ev['ai_marks']):.2f}</font>"
        conf_str = f"{float(ev['confidence']):.2f}"
        if ev.get("review_required"):
            conf_str += "<br/><font color='#B45309'>[Review]</font>"
        just = str(ev.get("justification", "")).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        rows.append([
            Paragraph(q_crit, small),
            Paragraph(marks_str, small),
            Paragraph(conf_str, small),
            Paragraph(just, small),
        ])

    tbl = Table(rows, colWidths=[24 * mm, 26 * mm, 18 * mm, 110 * mm], repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)
    doc.build(story)
    return out
