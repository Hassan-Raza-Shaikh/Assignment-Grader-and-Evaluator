"""Which marks to check first: a simple, explainable risk level per part.

Measured on the first real batch (6 AI341 scripts, instructor marks; D12). A part counts as wrong when the
proposed mark is 1 or more away from the instructor's; after the D12 fixes about 27% of parts were wrong.
What predicted a wrong mark:
- no answer of its own / marked against the whole problem (59%), the model unsure (52%), zero marks for a
  written answer (5 of 7): "high", open these first;
- any deduction at all (50%; full marks were wrong 9% of the time, because the marker's main error is being
  too harsh), hard to read (33%): "medium";
- only the trained scorer disagrees, or the cross-student check calls the mark inconsistent: "low". On real
  handwriting those flags were wrong-mark 16-24% and 34% of the time, below the base rate, so they are
  shown but do not raise the level.
These are readings of 6 scripts, not a fitted model, and are kept simple on purpose (viva rule 9).
"""

from __future__ import annotations

from gradeai.marking.schemas import Flag, StudentResult

HIGH = {"missing_answer", "low_confidence", "llm_error"}
MEDIUM = {"illegible", "unmapped_text", "near_duplicate"}
LEVELS = ("none", "low", "medium", "high")


def part_risk(kinds: set[str], awarded: float | None = None, max_marks: float | None = None,
              answered: bool = True) -> str:
    """Risk level of one part from the kinds of flag on it and, if given, the mark it was proposed."""
    marked = awarded is not None and max_marks
    if kinds & HIGH or (marked and answered and awarded <= 1e-9):
        return "high"
    if kinds & MEDIUM or (marked and awarded < max_marks - 1e-9):
        return "medium"
    return "low" if kinds else "none"


def student_risk(result: StudentResult, flags: list[Flag]) -> tuple[dict[str, str], int]:
    """(risk per question id, a score for ordering students). An unread page outranks everything, since
    those marks are not final; then high-risk parts, then medium."""
    mine = [f for f in flags if f.student_id == result.student_id]
    per_q = {q.question_id: part_risk({f.kind for f in mine if f.question_id == q.question_id},
                                      q.awarded, q.max_marks, bool(q.answer_text.strip()))
             for q in result.questions}
    general = {f.kind for f in mine if not f.question_id}
    score = (1000 if result.unread_pages else 0) + 10 * sum(r == "high" for r in per_q.values()) \
        + sum(r == "medium" for r in per_q.values()) + (5 if general & (HIGH | MEDIUM | {"identity"}) else 0)
    return per_q, score
