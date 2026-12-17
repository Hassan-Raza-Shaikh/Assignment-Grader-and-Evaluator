"""Write the marking results to one Excel workbook the instructor can hand in or edit.

Sheets:
  Marks       one row per student: name, roll no, marks per question part, total, %, flags
  Deductions  one row per student x question x criterion: awarded, lost, reason, evidence quote
  Answers     what the model read for every answer (so a wrong transcription is easy to spot)
  Flags       everything that needs a human look
  Rubric      the approved rubric the marks were based on
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from gradeai.marking.schemas import Flag, Rubric, StudentResult

HEADER_FILL = PatternFill("solid", fgColor="DDE3EA")
FLAG_FILL = PatternFill("solid", fgColor="FCE8C8")
INCOMPLETE_FILL = PatternFill("solid", fgColor="F8C9C4")


def build_tables(results: list[StudentResult], flags: list[Flag], rubric: Rubric) -> dict[str, pd.DataFrame]:
    flag_count: dict[str, int] = {}
    for f in flags:
        flag_count[f.student_id] = flag_count.get(f.student_id, 0) + 1

    marks_rows, ded_rows, ans_rows = [], [], []
    for r in results:
        row = {"Student ID": r.student_id, "Name": r.student_name, "Roll No": r.roll_number}
        for gq in r.questions:
            row[f"Q{gq.question_id} (/{gq.max_marks:g})"] = gq.awarded
        row["Total"] = r.total
        row["Out of"] = rubric.total_marks
        row["%"] = round(100 * r.total / rubric.total_marks, 1) if rubric.total_marks else None
        row["Flags"] = flag_count.get(r.student_id, 0)
        row["Status"] = ("Complete" if r.complete else
                         f"INCOMPLETE: page(s) {', '.join(map(str, r.unread_pages))} not read; retry in the app")
        marks_rows.append(row)

        for gq in r.questions:
            q = rubric.question(gq.question_id)
            crit_max = {c.id: c.marks for c in q.criteria} if q else {}
            crit_desc = {c.id: c.description for c in q.criteria} if q else {}
            for c in gq.criteria:
                mx = crit_max.get(c.criterion_id, 0.0)
                ded_rows.append({
                    "Student ID": r.student_id, "Name": r.student_name, "Question": gq.question_id,
                    "Criterion": c.criterion_id, "Criterion description": crit_desc.get(c.criterion_id, ""),
                    "Max": mx, "Awarded": c.awarded, "Lost": round(mx - c.awarded, 2),
                    "Reason": c.reason, "Evidence (student's words)": c.evidence,
                })
            ans_rows.append({
                "Student ID": r.student_id, "Question": gq.question_id, "Awarded": gq.awarded,
                "Max": gq.max_marks, "Trained-model second opinion": gq.second_opinion,
                "Model confidence": gq.confidence, "Legible": gq.legible,
                "Feedback": gq.comment, "Transcribed answer": gq.answer_text,
            })

    flag_rows = [{"Student ID": f.student_id, "Question": f.question_id, "Type": f.kind, "Detail": f.detail}
                 for f in flags]
    rubric_rows = [{"Question": q.id, "Question text": q.text, "Max marks": q.max_marks, "Criterion": c.id,
                    "Criterion marks": c.marks, "Criterion description": c.description,
                    "Model answer": q.model_answer} for q in rubric.questions for c in q.criteria]
    return {
        "Marks": pd.DataFrame(marks_rows),
        "Deductions": pd.DataFrame(ded_rows),
        "Answers": pd.DataFrame(ans_rows),
        "Flags": pd.DataFrame(flag_rows, columns=["Student ID", "Question", "Type", "Detail"]),
        "Rubric": pd.DataFrame(rubric_rows),
    }


def _style(ws, wide_cols: set[str]) -> None:
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "B2"
    for idx, cell in enumerate(ws[1], 1):
        letter = get_column_letter(idx)
        wide = str(cell.value) in wide_cols
        ws.column_dimensions[letter].width = 60 if wide else max(10, min(28, len(str(cell.value)) + 4))
        if wide:
            for row in ws.iter_rows(min_row=2, min_col=idx, max_col=idx):
                row[0].alignment = Alignment(wrap_text=True, vertical="top")


def _clean(value):
    """Drop control characters Excel cannot store. A model's reading can contain them (D16: the 4B reader wrote
    a terminal colour code into one answer) and openpyxl then refuses to save the whole workbook."""
    return ILLEGAL_CHARACTERS_RE.sub("", value) if isinstance(value, str) else value


def write_workbook(results: list[StudentResult], flags: list[Flag], rubric: Rubric, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tables = build_tables(results, flags, rubric)
    wide = {"Reason", "Evidence (student's words)", "Transcribed answer", "Detail", "Feedback",
            "Question text", "Criterion description", "Model answer"}
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in tables.items():
            df.map(_clean).to_excel(xw, sheet_name=name, index=False)
            _style(xw.sheets[name], wide)
        ws = xw.sheets["Marks"]
        flags_col = next((c.column for c in ws[1] if c.value == "Flags"), None)
        if flags_col:
            for row in ws.iter_rows(min_row=2):
                if (row[flags_col - 1].value or 0) > 0:
                    row[flags_col - 1].fill = FLAG_FILL
        status_col = next((c.column for c in ws[1] if c.value == "Status"), None)
        if status_col:
            for row in ws.iter_rows(min_row=2):
                if str(row[status_col - 1].value).startswith("INCOMPLETE"):
                    for cell in row:  # whole row red, so an unfinished mark is never copied as final
                        cell.fill = INCOMPLETE_FILL
    return path
