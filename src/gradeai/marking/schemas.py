"""Data shapes for the VLM marking pipeline (DECISIONS D9).

Pydantic models do two jobs: they validate what the local model returns, and their JSON schema is
sent to Ollama as `format`, which constrains the model to produce exactly this structure.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field


# ---------- rubric ----------

class Criterion(BaseModel):
    id: str = Field(description="Short id, e.g. 'C1'")
    description: str = Field(description="What earns these marks")
    marks: float = Field(ge=0, description="Marks available for this criterion")


class Question(BaseModel):
    id: str = Field(description="Question/part label as printed, e.g. '1', '2a', '3(ii)'")
    text: str = Field(description="The question text")
    max_marks: float = Field(ge=0)
    criteria: list[Criterion]
    model_answer: str = Field(default="", description="Expected answer or key points, if known")


class Rubric(BaseModel):
    title: str = Field(default="", description="Assignment / quiz name if one is given")
    questions: list[Question]
    approved: bool = False
    notes: str = Field(default="", description="General marking instructions from the instructor")

    @property
    def total_marks(self) -> float:
        return round(sum(q.max_marks for q in self.questions), 2)

    def question(self, qid: str) -> Question | None:
        return next((q for q in self.questions if q.id == qid), None)


# ---------- what the VLM returns ----------

class PageAnswer(BaseModel):
    question_id: str = Field(description="Which rubric question/part this text answers, or 'unknown'")
    text: str = Field(description="Verbatim transcription; diagrams described as [Diagram: ...]")
    legible: bool = Field(default=True, description="False if parts could not be read")


class PageTranscription(BaseModel):
    student_name: str = Field(default="", description="Name written on the page, if any")
    roll_number: str = Field(default="", description="Roll/registration number on the page, if any")
    # Asked for before `answers` on purpose: models skip unlabeled text at the top of a page unless a
    # field makes them look for it, and that text is usually the end of the previous page's answer.
    continuation: str = Field(default="", description="Writing at the top of the page BEFORE the first question "
                                                      "label (continues the previous page's answer); empty if none")
    answers: list[PageAnswer] = Field(default_factory=list)
    notes: str = Field(default="", description="Anything unreadable or unusual about the page (one short sentence)",
                       json_schema_extra={"maxLength": 300})  # bounds a repetition loop (llm.strict_schema)


# D16: writing the reply is most of the marking time (21 of 25 s per part, about 500 tokens). With
# GRADEAI_SHORT_REASONS=1 the prompt asks for one-sentence reasons and the grammar caps their length.
# "1": one sentence (at most 30 words); "2": two or three sentences (at most 60 words). Unset: as before.
SHORT_REASONS = os.environ.get("GRADEAI_SHORT_REASONS", "")
REASON_CHARS = {"1": 240, "2": 450}.get(SHORT_REASONS, 0)


class CriterionMark(BaseModel):
    criterion_id: str
    awarded: float = Field(ge=0)
    reason: str = Field(description="Why these marks were given or deducted",
                        json_schema_extra={"maxLength": REASON_CHARS} if REASON_CHARS else None)
    evidence: str = Field(default="", description="Short quote from the student's answer",
                          json_schema_extra={"maxLength": 120} if REASON_CHARS else None)


class QuestionGrade(BaseModel):
    question_id: str
    criteria: list[CriterionMark]
    comment: str = Field(default="", description="One-sentence overall feedback for the student",
                         json_schema_extra={"maxLength": 400})
    confidence: Literal["high", "medium", "low"] = "medium"


class GroupGrade(BaseModel):
    """Marks for several parts of one problem from one call (GRADE_GROUP=problem, D16)."""
    parts: list[QuestionGrade]


class ConsistencyIssue(BaseModel):
    student_id: str
    issue: str = Field(description="What looks inconsistent compared with other students")
    current_marks: float = Field(description="The marks this student was given")
    suggested_marks: float = Field(description="The marks that would be consistent; must differ from current_marks")


class ConsistencyReview(BaseModel):
    issues: list[ConsistencyIssue] = Field(default_factory=list)


# ---------- pipeline records (not produced by the VLM directly) ----------

class Flag(BaseModel):
    student_id: str
    question_id: str = ""
    kind: Literal[
        "illegible", "missing_answer", "low_confidence", "model_disagreement",
        "inconsistent", "near_duplicate", "llm_error", "unmapped_text", "identity",
    ]
    detail: str


class GradedQuestion(BaseModel):
    question_id: str
    max_marks: float
    awarded: float
    answer_text: str
    criteria: list[CriterionMark]
    comment: str = ""
    confidence: str = "medium"
    legible: bool = True
    second_opinion: float | None = None  # trained scorer's marks for the same answer (D9)
    pages: list[int] = Field(default_factory=list)  # 1-based pages of THIS student the answer was read from


class StudentResult(BaseModel):
    student_id: str
    student_name: str = ""
    roll_number: str = ""
    source_files: list[str]
    pages: int
    page_images: list[str] = Field(default_factory=list)  # rendered pages of THIS student (matters after a split)
    unread_pages: list[int] = Field(default_factory=list)  # 1-based pages the model failed to read: marks incomplete
    questions: list[GradedQuestion]
    model: str

    @property
    def complete(self) -> bool:
        """False if any page could not be read; its marks must not be reported as if final."""
        return not self.unread_pages

    @property
    def total(self) -> float:
        return round(sum(q.awarded for q in self.questions), 2)
