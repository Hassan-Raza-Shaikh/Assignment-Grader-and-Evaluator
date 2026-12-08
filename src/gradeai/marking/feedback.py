"""One feedback PDF per student, to hand back after the instructor has reviewed the marks.

Every line comes from the stored grading record: the rubric criterion, the marks awarded, the reason
(including any "[Changed by ...]" note from an instructor override) and the quoted evidence. Nothing new
is generated here, so the feedback cannot say anything the marking record does not (CLAUDE.md rule 8).
Review flags are internal to the instructor and are not printed.
"""

from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path

import pymupdf

from gradeai.marking.schemas import Rubric, StudentResult

A4 = pymupdf.paper_rect("a4")
MARGIN = 50
CSS = """
body { font-family: sans-serif; font-size: 10pt; line-height: 1.35; }
h1 { font-size: 15pt; margin: 0 0 4px 0; }
h2 { font-size: 11.5pt; margin: 14px 0 4px 0; border-bottom: 1px solid #bbb; }
.meta { color: #444; margin-bottom: 8px; }
.crit { margin: 6px 0 2px 0; }
.ev { color: #555; font-style: italic; margin: 2px 0 0 14px; }
.lost { color: #a33; }
"""


OVERRIDE = re.compile(r"\[Changed by (?P<who>[^\]]*?) to (?P<to>[\d.]+): (?P<why>[^\]]*)\]")


def student_reason(reason: str) -> str:
    """If the instructor changed this mark, show only their reason: the model's original reason argues for
    the old mark and would contradict the final one. The full history stays in the Excel file."""
    changes = list(OVERRIDE.finditer(reason or ""))
    if not changes:
        return reason
    last = changes[-1]
    return f"Marked by {last['who']}: {last['why'].strip()}"


def _e(text: str) -> str:
    return html.escape(text or "").replace("\n", "<br/>")


def student_html(r: StudentResult, rubric: Rubric) -> str:
    who = " · ".join(x for x in (r.student_name, r.roll_number) if x) or r.student_id
    pct = f" ({100 * r.total / rubric.total_marks:.0f}%)" if rubric.total_marks else ""
    parts = [f"<h1>{_e(rubric.title or 'Assignment feedback')}</h1>",
             f"<div class='meta'><b>{_e(who)}</b><br/>Total: <b>{r.total:g} / {rubric.total_marks:g}</b>{pct}</div>"]
    for gq in r.questions:
        q = rubric.question(gq.question_id)
        parts.append(f"<h2>Question {_e(gq.question_id)}: {gq.awarded:g} / {gq.max_marks:g}</h2>")
        if q is not None:
            parts.append(f"<div class='meta'>{_e(q.text[:400])}</div>")
        for c in gq.criteria:
            crit = next((x for x in (q.criteria if q else []) if x.id == c.criterion_id), None)
            out_of = crit.marks if crit else 0
            lost = out_of - c.awarded
            head = f"<b>{_e(crit.description if crit else c.criterion_id)}</b>: {c.awarded:g} / {out_of:g}"
            if lost > 0:
                head += f" <span class='lost'>(−{lost:g})</span>"
            parts.append(f"<div class='crit'>{head}<br/>{_e(student_reason(c.reason))}</div>")
            if c.evidence:
                parts.append(f"<div class='ev'>Your answer: “{_e(c.evidence)}”</div>")
        if gq.comment:
            parts.append(f"<div class='crit'>{_e(gq.comment)}</div>")
    return "".join(parts)


def write_student_pdf(r: StudentResult, rubric: Rubric, path: Path) -> Path:
    """Lay the feedback out over as many A4 pages as it needs."""
    story = pymupdf.Story(html=student_html(r, rubric), user_css=CSS)
    writer = pymupdf.DocumentWriter(str(path))
    where = A4 + (MARGIN, MARGIN, -MARGIN, -MARGIN)
    more = True
    while more:
        dev = writer.begin_page(A4)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return path


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "student"


def write_feedback_zip(results: list[StudentResult], rubric: Rubric, out_dir: Path) -> Path:
    """Write feedback/<roll>_<name>.pdf for every student and a zip of them all; returns the zip path."""
    folder = Path(out_dir) / "feedback"
    folder.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    pdfs = []
    for r in results:
        if not r.complete:
            continue  # marks are not final while a page is unread; the app says so and offers a retry
        stem = _safe("_".join(x for x in (r.roll_number, r.student_name) if x) or r.student_id)
        while stem in used:  # two students with the same name/roll must not overwrite each other
            stem += "_2"
        used.add(stem)
        pdfs.append(write_student_pdf(r, rubric, folder / f"{stem}.pdf"))
    zpath = Path(out_dir) / "feedback.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in pdfs:
            z.write(p, p.name)
    return zpath
