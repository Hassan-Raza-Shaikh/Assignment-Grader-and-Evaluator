"""Cross-student checks per question, so similar answers get similar marks.

Two checks, both producing flags for the instructor (marks are never changed automatically):
  * near-duplicate answers with clearly different marks (deterministic, difflib);
  * a text-only VLM review of all students' marks for one question at a time.
"""

from __future__ import annotations

import difflib
import re
from typing import Callable

from gradeai.marking.llm import DEFAULT_MODEL, LLMError, ask
from gradeai.marking.schemas import ConsistencyReview, Flag, Rubric, StudentResult

CHUNK = 15  # students per review call; keeps the prompt inside a local model's context

REVIEW_PROMPT = """You are moderating marks for Question {qid} ({max_marks} marks): {qtext}

Rubric criteria:
{criteria}

Below are several students' answers with the marks they were given. Find marks that are inconsistent
with how other, similar answers were marked (too generous or too harsh for the same quality of answer).
Only report students whose marks should CHANGE. Do not list students whose marks are already fair, and it is
fine (and common) to report none.

{entries}

For each issue give the exact student_id, what is inconsistent, current_marks, and suggested_marks (different
from current_marks)."""


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def near_duplicate_flags(results: list[StudentResult], rubric: Rubric, ratio: float = 0.92) -> list[Flag]:
    flags = []
    for q in rubric.questions:
        rows = [(r.student_id, gq) for r in results for gq in r.questions
                if gq.question_id == q.id and len(gq.answer_text) >= 30]
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                (sa, a), (sb, b) = rows[i], rows[j]
                if abs(a.awarded - b.awarded) <= 0.25 * q.max_marks:
                    continue
                if difflib.SequenceMatcher(None, _norm(a.answer_text), _norm(b.answer_text)).ratio() >= ratio:
                    for s, other, mine, theirs in ((sa, sb, a.awarded, b.awarded), (sb, sa, b.awarded, a.awarded)):
                        flags.append(Flag(student_id=s, question_id=q.id, kind="near_duplicate",
                                          detail=f"Answer nearly identical to {other}'s, but marked {mine} vs {theirs}."))
    return flags


def keep_issue(suggested: float, awarded: float, max_marks: float) -> bool:
    """Keep a moderation issue only if it asks for a real change. Some models list every student, including
    ones whose mark they call fair; without this filter the Flags sheet fills with noise."""
    return abs(suggested - awarded) >= max(0.5, 0.1 * max_marks)


def review_flags(results: list[StudentResult], rubric: Rubric, model: str = DEFAULT_MODEL,
                 on_step: Callable[[str], None] | None = None) -> list[Flag]:
    flags = []
    note = on_step or (lambda _m: None)
    for q in rubric.questions:
        rows = [(r.student_id, gq) for r in results for gq in r.questions if gq.question_id == q.id]
        if len(rows) < 3:
            continue  # nothing to compare against
        criteria = "\n".join(f"- {c.id} ({c.marks}): {c.description}" for c in q.criteria)
        awarded = {s: gq.awarded for s, gq in rows}
        for start in range(0, len(rows), CHUNK):
            note(f"Consistency check: {q.id} ({start + 1}-{min(start + CHUNK, len(rows))} of {len(rows)})")
            entries = "\n\n".join(
                f"student_id: {s}\nmarks: {gq.awarded}/{q.max_marks}\nanswer: {gq.answer_text[:500] or '[NO ANSWER]'}\n"
                f"reasons: " + " | ".join(f"{c.criterion_id} {c.awarded}: {c.reason[:150]}" for c in gq.criteria)
                for s, gq in rows[start:start + CHUNK]
            )
            prompt = REVIEW_PROMPT.format(qid=q.id, max_marks=q.max_marks, qtext=q.text[:300],
                                          criteria=criteria, entries=entries)
            try:
                rev = ask(prompt, ConsistencyReview, model=model, num_ctx=16384, max_tokens=1500, stage="moderate")
            except LLMError as exc:
                flags.append(Flag(student_id="(all)", question_id=q.id, kind="llm_error",
                                  detail=f"Consistency check failed: {exc}"))
                continue
            for issue in rev.issues:
                if issue.student_id not in awarded:
                    continue  # ignore invented ids
                if not keep_issue(issue.suggested_marks, awarded[issue.student_id], q.max_marks):
                    continue  # the "issue" does not ask for a different mark
                flags.append(Flag(student_id=issue.student_id, question_id=q.id, kind="inconsistent",
                                  detail=f"{issue.issue[:400]} Given {awarded[issue.student_id]:g}, "
                                         f"moderator suggests {issue.suggested_marks:g}."))
    return flags
