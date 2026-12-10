"""Draft a rubric from the question paper (and optional answer key / instructor rubric text).

The VLM only proposes the rubric. The instructor edits and approves it in the app before any
grading runs, which is what makes the later marks defensible.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from gradeai.utils.atomic import write_text_atomic
from gradeai.marking.llm import DEFAULT_MODEL, ask
from gradeai.marking.schemas import Question, Rubric

SYSTEM = (
    "You are an experienced university instructor preparing a marking scheme. "
    "Be precise, use the question labels exactly as printed, and never invent questions."
)

DRAFT_PROMPT = """Read the question paper in the images{key_clause}.

Produce a marking rubric:
- title: the assignment / quiz name printed on the paper (e.g. "AI341 Quiz 2"), or "" if none.
- One entry per part the student answers separately. If a question or problem has lettered or numbered
  sub-parts (a), b), (i), (ii)), make one entry for EACH sub-part, never one entry for the whole problem.
  id: the question number followed by the part label as printed (e.g. "1", "2a", "3(ii)"; problem 4 part c -> "4c").
- text: the full wording of that part, including any values or definitions it needs from the problem's
  introduction, so the part can be marked on its own.
- max_marks: the marks printed for that part. If marks are printed only for the whole problem, divide them
  across its parts by the work each part needs, keep the problem's total, and say so in notes. If no marks
  are printed at all, choose sensible marks and say so in notes.
- criteria: 1 to 4 concrete, checkable criteria per part. Their marks must add up to max_marks.
- model_answer: the expected answer or key points (from the answer key if given, otherwise your own best answer).
- notes: anything the instructor should check, such as marks you divided or chose.
{extra}"""

TEXT_PROMPT = """Convert this marking scheme into the rubric structure. Keep every question, label, mark and
criterion the instructor wrote; do not add or drop marks. Criteria marks must add up to each question's max_marks.
Put the assignment name (if given) in title, and general instructions that apply to every question (for example
"ignore spelling") in notes. Use the question labels as written, without a leading "Q" (Q2a -> 2a).

Question paper text (may be empty):
{paper}

Instructor's marking scheme:
{scheme}
"""


def _fix_marks(rubric: Rubric) -> Rubric:
    """Make criterion marks add up to the question's max marks (printed marks win)."""
    fixes = []
    for q in rubric.questions:
        total = sum(c.marks for c in q.criteria)
        if q.max_marks <= 0 and total > 0:
            q.max_marks = total
        elif q.criteria and abs(total - q.max_marks) > 1e-6:
            if total > 0:
                for c in q.criteria:
                    c.marks = round(c.marks * q.max_marks / total, 2)
            else:
                share = round(q.max_marks / len(q.criteria), 2)
                for c in q.criteria:
                    c.marks = share
            fixes.append(q.id)
        # Labels as printed but without a "Q"/"Question" prefix (the app adds "Q" itself), and criteria named
        # C1, C2, ... per question: models invent ids like "Q1a" that look like question parts.
        q.id = re.sub(r"^(question|ques|q)\s*\.?\s*(?=\d)", "", q.id.strip(), flags=re.I) or q.id.strip()
        for i, c in enumerate(q.criteria, 1):
            c.id = f"C{i}"
    if fixes:
        rubric.notes = (rubric.notes + f" [Auto-adjusted criterion marks to match max marks for: {', '.join(fixes)}]").strip()
    rubric.approved = False
    return rubric


def draft_rubric(
    paper_pages: list[Path],
    key_pages: list[Path] | None = None,
    instructions: str = "",
    model: str = DEFAULT_MODEL,
) -> Rubric:
    """Ask the VLM to read the question paper (and answer key) images and propose a rubric."""
    key_pages = key_pages or []
    prompt = DRAFT_PROMPT.format(
        key_clause=" followed by the answer key / marking guide" if key_pages else "",
        extra=f"\nInstructor's instructions: {instructions}" if instructions else "",
    )
    pages = list(paper_pages) + list(key_pages)
    if len(pages) <= 4:
        # One entry per sub-part makes long replies (25 parts on the real AI341 paper, D13), so allow room.
        return _fix_marks(ask(prompt, Rubric, model=model, images=pages, system=SYSTEM, max_tokens=14000,
                              num_ctx=32768))
    # Long papers: one page at a time, then merge (small local models handle few images per call).
    merged: dict[str, Question] = {}
    for page in pages:
        part = ask(prompt + "\nThis is one page of a longer paper; list only questions visible on it.",
                   Rubric, model=model, images=[page], system=SYSTEM)
        for q in part.questions:
            merged.setdefault(q.id, q)
    return _fix_marks(Rubric(questions=list(merged.values())))


def rubric_from_text(scheme: str, paper_text: str = "", model: str = DEFAULT_MODEL) -> Rubric:
    """Structure an instructor-written marking scheme (pasted text) without changing its marks."""
    return _fix_marks(ask(TEXT_PROMPT.format(paper=paper_text, scheme=scheme), Rubric, model=model, system=SYSTEM))


def save_rubric(rubric: Rubric, path: str | Path) -> None:
    write_text_atomic(path, rubric.model_dump_json(indent=2))


def load_rubric(path: str | Path) -> Rubric:
    return Rubric.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


RUBRIC_COLUMNS = ["question", "question_text", "max_marks", "criterion", "criterion_marks",
                  "criterion_description", "model_answer"]


def rubric_to_rows(rubric: Rubric) -> list[dict]:
    """Flatten to one row per criterion, so the instructor can edit it as a table."""
    return [{"question": q.id, "question_text": q.text, "max_marks": q.max_marks, "criterion": c.id,
             "criterion_marks": c.marks, "criterion_description": c.description, "model_answer": q.model_answer}
            for q in rubric.questions for c in q.criteria]


def rows_to_rubric(rows: list[dict], title: str = "", notes: str = "") -> tuple[Rubric, list[str]]:
    """Rebuild a rubric from edited rows. Returns (rubric, problems); problems must be empty to approve."""
    from gradeai.marking.schemas import Criterion

    problems: list[str] = []
    order: list[str] = []
    qs: dict[str, Question] = {}
    for i, r in enumerate(rows, 1):
        qid = str(r.get("question") or "").strip()
        if not qid:
            continue
        def num(key: str) -> float:
            try:
                return float(r.get(key) or 0)
            except (TypeError, ValueError):
                problems.append(f"Row {i}: '{key}' is not a number.")
                return 0.0
        if qid not in qs:
            order.append(qid)
            qs[qid] = Question(id=qid, text=str(r.get("question_text") or ""), max_marks=num("max_marks"),
                               model_answer=str(r.get("model_answer") or ""), criteria=[])
        q = qs[qid]
        q.text = q.text or str(r.get("question_text") or "")
        q.model_answer = q.model_answer or str(r.get("model_answer") or "")
        q.max_marks = q.max_marks or num("max_marks")
        cid = str(r.get("criterion") or "").strip() or f"C{len(q.criteria) + 1}"
        q.criteria.append(Criterion(id=cid, description=str(r.get("criterion_description") or ""),
                                    marks=num("criterion_marks")))
    for q in qs.values():
        total = round(sum(c.marks for c in q.criteria), 2)
        if abs(total - q.max_marks) > 1e-6:
            problems.append(f"Question {q.id}: criteria add up to {total:g} but max marks is {q.max_marks:g}.")
        if not q.text.strip():
            problems.append(f"Question {q.id}: question text is empty.")
        if len({c.id for c in q.criteria}) != len(q.criteria):
            problems.append(f"Question {q.id}: criterion ids repeat.")
    if not qs:
        problems.append("The rubric has no questions.")
    return Rubric(title=title, notes=notes, questions=[qs[k] for k in order]), problems


def rubric_problems(rubric: Rubric) -> list[str]:
    """What must be fixed before a rubric can be approved (same rules as the table editor)."""
    problems: list[str] = []
    if not rubric.questions:
        problems.append("The rubric has no questions.")
    ids = [q.id.strip() for q in rubric.questions]
    for qid in {i for i in ids if ids.count(i) > 1}:
        problems.append(f"Question label {qid!r} is used more than once.")
    for n, q in enumerate(rubric.questions, 1):
        name = f"Question {q.id}" if q.id.strip() else f"Question #{n}"
        if not q.id.strip():
            problems.append(f"{name}: needs a label, e.g. 1 or 2a.")
        if not q.text.strip():
            problems.append(f"{name}: question text is empty.")
        if not q.criteria:
            problems.append(f"{name}: add at least one criterion.")
        total = round(sum(c.marks for c in q.criteria), 2)
        if q.criteria and abs(total - q.max_marks) > 1e-6:
            problems.append(f"{name}: criteria add up to {total:g} but the question is worth {q.max_marks:g}.")
        if q.max_marks <= 0:
            problems.append(f"{name}: marks must be more than 0.")
        cids = [c.id for c in q.criteria]
        if len(set(cids)) != len(cids):
            problems.append(f"{name}: criterion ids repeat.")
        for c in q.criteria:
            if not c.description.strip():
                problems.append(f"{name}, {c.id}: say what earns these marks.")
    return problems
