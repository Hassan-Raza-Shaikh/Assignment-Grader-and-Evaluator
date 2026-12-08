"""Read and grade one student's submission with the local VLM.

Two steps, on purpose:
  1. transcribe: one call per page image -> text per question part (handwriting, maths, diagrams);
  2. grade: one text-only call per question part, against the approved rubric.
Keeping reading and judging apart makes each step easier for a small local model, lets the
instructor see exactly what the model read, and lets the trained scorer check the same text.
Every reply is cached on disk, so a re-run or a crash does not redo finished work.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Callable, TypeVar

from pydantic import BaseModel

from gradeai.marking.ingest import Submission
from gradeai.marking.llm import DEFAULT_MODEL, LLMError, ask
from gradeai.utils.atomic import write_text_atomic
from gradeai.marking.schemas import (
    Criterion,
    CriterionMark,
    Flag,
    GradedQuestion,
    PageTranscription,
    Question,
    QuestionGrade,
    Rubric,
    StudentResult,
)

PROMPT_VERSION = "v3"  # v3: continuation field
T = TypeVar("T", bound=BaseModel)
CACHE_STATS = {"hit": 0, "miss": 0}  # read by run.py so timings from cached re-runs are not mistaken for speed

TRANSCRIBE_SYSTEM = (
    "You transcribe students' handwritten exam answers exactly as written. You never correct, "
    "improve or complete the student's work, and you never grade."
)
TRANSCRIBE_PROMPT = """This image is page {page_no} of one student's answer script.

Questions on this paper (label: question):
{questions}

Transcribe ALL writing on this page; do not skip anything.
- continuation: any writing at the top of the page before the first question label. It usually continues
  the previous page's answer (the previous page ended in question {prev_qid}). Leave empty if the page starts
  with a question label.
- answers: one entry per labelled answer. question_id: the label the student wrote (match it to the list
  above); "unknown" if you cannot tell.
- text: exactly what the student wrote, including mistakes and crossed-out-but-readable working only if
  it is clearly part of the answer. Write maths in plain text (x^2, sqrt(x), a/b, integral(...)).
  Describe any diagram, graph or table as [Diagram: ...] with its labels and values.
- legible: false if any part is unreadable; write [illegible] where words cannot be read.
Put the student's name in student_name and the roll/registration number in roll_number exactly as
written (leave them empty if not on this page). Do not put them in notes."""

GRADE_SYSTEM = (
    "You are a fair, consistent university examiner. You mark strictly against the rubric, give partial "
    "credit where the rubric allows it, and explain every deduction in terms of the student's own words."
)
GRADE_PROMPT = """Mark this answer.

Question {qid} ({max_marks} marks): {qtext}

Expected answer / key points:
{model_answer}

Rubric criteria (award between 0 and the criterion's marks, in steps of 0.5):
{criteria}
{notes}
Student's answer (transcribed from handwriting; [illegible] marks unreadable words):
\"\"\"{answer}\"\"\"

For every criterion give: criterion_id, awarded, reason (what is right, what is missing or wrong, and why
marks were deducted), evidence (a short exact quote from the student's answer, or "" if nothing relevant).
If the answer is blank or irrelevant, award 0 for each criterion and say so.
confidence: "low" if the transcription looks garbled or you are unsure how to apply the rubric."""


def norm_label(label: str) -> str:
    """'Q2(a).' / 'Question 2 a)' / '2a' -> '2a'. Students and models write labels many ways."""
    s = label.strip().lower()
    s = re.sub(r"^(question|ques|qn|q)\s*\.?\s*", "", s)
    return re.sub(r"[\s().\[\]:\-_]", "", s)


def match_question(label: str, rubric: Rubric) -> str | None:
    """Map a written label to a rubric question id, or None if it matches nothing."""
    target = norm_label(label)
    if not target:
        return None
    for q in rubric.questions:
        if norm_label(q.id) == target:
            return q.id
    return None


def identity_from_notes(notes: str) -> tuple[str, str]:
    """Some models write 'The student's name is X and roll number is Y' into notes instead of the fields."""
    name = re.search(r"name\s*(?:is|:)\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,3})", notes or "")
    # A roll number must contain a digit: "roll number are not present" once produced the roll "are",
    # which then looked like a different student and split one script in two.
    roll = re.search(r"(?:roll|registration|reg\.?)\s*(?:no\.?|number)?\s*(?:is|:)?\s*"
                     r"([A-Za-z0-9/\-]*\d[A-Za-z0-9/\-]*)", notes or "", re.I)
    name_s = name.group(1).strip() if name else ""
    if name_s.split(" ")[0].lower() in {"not", "none", "unknown", "missing", "illegible", "unclear", "absent", "n/a"}:
        name_s = ""
    roll_s = roll.group(1).strip() if roll and len(roll.group(1)) >= 3 else ""
    return name_s, roll_s


def _cache_path(cache_dir: Path, model: str, kind: str, key: str) -> Path:
    safe_model = model.replace(":", "_").replace("/", "_")
    return cache_dir / "llm" / safe_model / kind / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"


def _cached(cache_dir: Path | None, model: str, kind: str, key: str, schema: type[T], fn: Callable[[], T]) -> T:
    if cache_dir is None:
        return fn()
    path = _cache_path(cache_dir, model, kind, key)
    if path.exists():
        try:
            cached = schema.model_validate(json.loads(path.read_text(encoding="utf-8")))
            CACHE_STATS["hit"] += 1
            return cached
        except ValueError:  # unreadable or from an older schema: ask the model again
            path.unlink(missing_ok=True)
    CACHE_STATS["miss"] += 1
    result = fn()
    write_text_atomic(path, result.model_dump_json(indent=2))
    return result


def transcribe_page(page: Path, rubric: Rubric, page_no: int, prev_qid: str,
                    model: str = DEFAULT_MODEL, cache_dir: Path | None = None) -> PageTranscription:
    questions = "\n".join(f"{q.id}: {q.text[:200]}" for q in rubric.questions)
    prompt = TRANSCRIBE_PROMPT.format(page_no=page_no, questions=questions, prev_qid=prev_qid or "unknown")
    key = f"{PROMPT_VERSION}|{hashlib.sha1(page.read_bytes()).hexdigest()}|{prompt}"
    return _cached(cache_dir, model, "transcribe", key, PageTranscription,
                   lambda: ask(prompt, PageTranscription, model=model, images=[page], system=TRANSCRIBE_SYSTEM,
                               max_tokens=3000))


def _format_criteria(criteria: list[Criterion]) -> str:
    return "\n".join(f"- {c.id} ({c.marks} marks): {c.description}" for c in criteria)


def _snap(x: float, cap: float) -> float:
    """Clamp to [0, cap] and round to the nearest 0.25 so marks look like an examiner's."""
    return round(min(max(float(x), 0.0), cap) * 4) / 4


def grade_answer(question: Question, answer: str, rubric_notes: str = "",
                 model: str = DEFAULT_MODEL, cache_dir: Path | None = None) -> QuestionGrade:
    prompt = GRADE_PROMPT.format(
        qid=question.id, max_marks=question.max_marks, qtext=question.text,
        model_answer=question.model_answer or "(not given; use the criteria)",
        criteria=_format_criteria(question.criteria),
        notes=f"\nInstructor's marking notes: {rubric_notes}\n" if rubric_notes else "",
        answer=answer or "[NO ANSWER]",
    )
    key = f"{PROMPT_VERSION}|{prompt}"
    raw = _cached(cache_dir, model, "grade", key, QuestionGrade,
                  lambda: ask(prompt, QuestionGrade, model=model, system=GRADE_SYSTEM, num_ctx=8192,
                               max_tokens=1200))
    # Keep exactly one mark per rubric criterion, capped at its marks.
    by_id = {c.criterion_id.strip(): c for c in raw.criteria}
    fixed = []
    for crit in question.criteria:
        got = by_id.get(crit.id)
        if got is None:
            fixed.append(CriterionMark(criterion_id=crit.id, awarded=0.0,
                                       reason="The model did not assess this criterion; check manually."))
            raw.confidence = "low"
        else:
            got.criterion_id = crit.id
            got.awarded = _snap(got.awarded, crit.marks)
            fixed.append(got)
    raw.criteria = fixed
    raw.question_id = question.id
    return raw


def transcribe_submission(
    sub: Submission, rubric: Rubric, model: str = DEFAULT_MODEL, cache_dir: Path | None = None,
    on_step: Callable[[str], None] | None = None,
) -> tuple[list[PageTranscription | None], list[Flag]]:
    """Read every page in order. A page the model fails on is None (and flagged), so page numbers stay aligned."""
    note = on_step or (lambda _m: None)
    trs: list[PageTranscription | None] = []
    flags: list[Flag] = []
    prev_qid = ""
    for i, page in enumerate(sub.pages, 1):
        note(f"{sub.student_id}: reading page {i}/{len(sub.pages)}")
        try:
            tr = transcribe_page(page, rubric, i, prev_qid, model=model, cache_dir=cache_dir)
        except LLMError as exc:
            flags.append(Flag(student_id=sub.student_id, kind="llm_error", detail=f"Page {i}: {exc}"))
            trs.append(None)
            continue
        trs.append(tr)
        for ans in tr.answers:
            prev_qid = match_question(ans.question_id, rubric) or prev_qid
    return trs, flags


def page_identity(tr: PageTranscription | None) -> tuple[str, str]:
    """(name, roll) written on this page, with the notes fallback for models that ignore the fields."""
    if tr is None:
        return "", ""
    note_name, note_roll = identity_from_notes(tr.notes)
    return (tr.student_name.strip() or note_name), (tr.roll_number.strip() or note_roll)


def same_student(a: tuple[str, str], b: tuple[str, str]) -> bool | None:
    """True if the roll numbers match or the names are close (one may be misread); False if they can be
    compared and both differ; None if they cannot be compared (e.g. one page has only a name, the other
    only a roll). Only a clear False starts a new student, so a misread name alone never splits a script."""
    (na, ra), (nb, rb) = a, b
    ra, rb = (re.sub(r"[^a-z0-9]", "", r.lower()) for r in (ra, rb))
    na, nb = (" ".join(n.lower().split()) for n in (na, nb))
    if ra and rb and ra == rb:
        return True
    if na and nb and difflib.SequenceMatcher(None, na, nb).ratio() >= 0.8:
        return True
    if (ra and rb) or (na and nb):
        return False
    return None


def split_by_identity(sub: Submission, trs: list[PageTranscription | None]
                      ) -> list[tuple[Submission, list[PageTranscription | None]]]:
    """Split a file/folder that holds several students (a scanned stack, a folder of everyone's photos).
    A new student starts on a page whose name/roll clearly differs from the current student's; pages with
    no name stay with the student before them. Returns [(sub, trs)] unchanged when there is one student."""
    pieces: list[tuple[int, list[int], tuple[str, str]]] = []  # (first page no., page indexes, identity)
    cur: list[int] = []
    cur_id = ("", "")
    for i, tr in enumerate(trs):
        ident = page_identity(tr)
        if cur and any(ident) and any(cur_id) and same_student(cur_id, ident) is False:
            pieces.append((cur[0] + 1, cur, cur_id))
            cur, cur_id = [], ("", "")
        cur.append(i)
        cur_id = (cur_id[0] or ident[0], cur_id[1] or ident[1])
    pieces.append((cur[0] + 1, cur, cur_id))
    if len(pieces) == 1:
        return [(sub, trs)]
    out = []
    for first, idx, (name, roll) in pieces:
        last = idx[-1] + 1
        part = Submission(student_id=f"{sub.student_id}_p{first}", files=sub.files,
                          pages=[sub.pages[i] for i in idx],
                          note=f"{sub.student_id} held {len(pieces)} students; this one is pages {first}-{last}"
                               f" ({name or roll or 'no name found'}). Check the split is right.")
        out.append((part, [trs[i] for i in idx]))
    return out


def grade_transcribed(
    sub: Submission,
    trs: list[PageTranscription | None],
    rubric: Rubric,
    model: str = DEFAULT_MODEL,
    cache_dir: Path | None = None,
    scorer=None,
    on_step: Callable[[str], None] | None = None,
) -> tuple[StudentResult, list[Flag]]:
    """Assemble one student's answers per question from their page transcriptions, grade each, collect flags."""
    flags: list[Flag] = []
    if sub.note:
        flags.append(Flag(student_id=sub.student_id, kind="identity", detail=sub.note))
    note = on_step or (lambda _m: None)
    texts: dict[str, list[str]] = {}
    legible: dict[str, bool] = {}
    name = roll = ""
    last_qid = ""  # question the previous page ended on, for unlabeled text at the top of a page
    for i, tr in enumerate(trs, 1):
        if tr is None:
            flags.append(Flag(student_id=sub.student_id, kind="llm_error",
                              detail=f"Page {i} could not be read by the model, so this student's marks are "
                                     "INCOMPLETE. Use 'Retry unread pages' in Review."))
            continue
        page_name, page_roll = page_identity(tr)
        name, roll = name or page_name, roll or page_roll
        cont = tr.continuation.strip()
        if cont and not any(cont == a.text.strip() for a in tr.answers):  # some models also repeat it in answers
            if last_qid:
                texts.setdefault(last_qid, []).append(cont)
            else:
                flags.append(Flag(student_id=sub.student_id, kind="unmapped_text",
                                  detail=f"Page {i}: unlabeled text at the top of the first page: {cont[:150]}"))
        for ans in tr.answers:
            qid = match_question(ans.question_id, rubric)
            if qid is None:
                if ans.text.strip():
                    flags.append(Flag(student_id=sub.student_id, kind="unmapped_text",
                                      detail=f"Page {i}: text not matched to a question: {ans.text[:150]}"))
                continue
            texts.setdefault(qid, []).append(ans.text.strip())
            legible[qid] = legible.get(qid, True) and ans.legible
            last_qid = qid

    graded: list[GradedQuestion] = []
    for q in rubric.questions:
        answer = "\n".join(t for t in texts.get(q.id, []) if t)
        if not answer:
            flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="missing_answer",
                              detail="No answer found for this part (blank, or written under another label)."))
        note(f"{name or sub.student_id}: marking Q{q.id}")
        try:
            g = grade_answer(q, answer, rubric.notes, model=model, cache_dir=cache_dir)
        except LLMError as exc:
            flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="llm_error", detail=str(exc)))
            g = QuestionGrade(question_id=q.id, confidence="low", criteria=[
                CriterionMark(criterion_id=c.id, awarded=0.0, reason="Not marked: model error.") for c in q.criteria])
        gq = GradedQuestion(
            question_id=q.id, max_marks=q.max_marks, awarded=round(sum(c.awarded for c in g.criteria), 2),
            answer_text=answer, criteria=g.criteria, comment=g.comment, confidence=g.confidence,
            legible=legible.get(q.id, True),
        )
        if not gq.legible:
            flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="illegible",
                              detail="Parts of this answer could not be read; check the page."))
        if gq.confidence == "low" and answer:
            flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="low_confidence",
                              detail="The model was unsure about this mark."))
        if scorer is not None and answer:
            gq.second_opinion = scorer.score_question(q, answer)
            gap = abs(gq.second_opinion - gq.awarded)
            if gap > max(1.0, 0.3 * q.max_marks):
                flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="model_disagreement",
                                  detail=f"Marking model gave {gq.awarded:g}, our trained scorer gave "
                                         f"{gq.second_opinion:g} (out of {q.max_marks:g}). Check the answer."))
        graded.append(gq)

    if not name and not roll:
        flags.append(Flag(student_id=sub.student_id, kind="identity",
                          detail="No name or roll number found on the pages; identified by file/folder name only."))
    result = StudentResult(
        student_id=sub.student_id, student_name=name, roll_number=roll,
        source_files=[str(f) for f in sub.files], pages=len(sub.pages),
        page_images=[str(p) for p in sub.pages], questions=graded, model=model,
        unread_pages=[i for i, tr in enumerate(trs, 1) if tr is None],
    )
    return result, flags


def grade_submission(
    sub: Submission,
    rubric: Rubric,
    model: str = DEFAULT_MODEL,
    cache_dir: Path | None = None,
    scorer=None,
    on_step: Callable[[str], None] | None = None,
) -> tuple[StudentResult, list[Flag]]:
    """Read and grade one submission as a single student (no splitting)."""
    trs, _ = transcribe_submission(sub, rubric, model, cache_dir, on_step)  # unread pages are flagged below
    return grade_transcribed(sub, trs, rubric, model, cache_dir, scorer, on_step)
