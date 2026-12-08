"""SQLAlchemy ORM models for the Classify prototype (spec §17, extended with audit trail)."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from gradeai.utils.paths import DATA_DIR


class Base(DeclarativeBase):
    pass


class Assignment(Base):
    __tablename__ = "assignments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    assignment_key: Mapped[str] = mapped_column(String(80), unique=True)
    title: Mapped[str] = mapped_column(String(255))
    assignment_file: Mapped[str] = mapped_column(Text)
    total_marks: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(30), default="setup")


class Question(Base):
    __tablename__ = "questions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    assignment_id: Mapped[int] = mapped_column(ForeignKey("assignments.id"))
    question_number: Mapped[str] = mapped_column(String(20))
    question_text: Mapped[str] = mapped_column(Text)
    max_marks: Mapped[float] = mapped_column(Float)
    question_type: Mapped[str] = mapped_column(String(30), default="theory")


class RubricVersion(Base):
    __tablename__ = "rubric_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    assignment_id: Mapped[int] = mapped_column(ForeignKey("assignments.id"))
    version: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20), default="draft")
    generated_by: Mapped[str] = mapped_column(String(30), default="instructor")
    approved_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    approved_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)
    rubric_json: Mapped[dict] = mapped_column(JSON)


class RubricCriterion(Base):
    __tablename__ = "rubric_criteria"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("questions.id"))
    criterion_id: Mapped[str] = mapped_column(String(30))
    description: Mapped[str] = mapped_column(Text)
    max_marks: Mapped[float] = mapped_column(Float)
    expected_concepts: Mapped[list | None] = mapped_column(JSON, nullable=True)


class Student(Base):
    __tablename__ = "students"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_identifier: Mapped[str] = mapped_column(String(100), unique=True)


class Submission(Base):
    __tablename__ = "submissions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    assignment_id: Mapped[int] = mapped_column(ForeignKey("assignments.id"))
    student_id: Mapped[int] = mapped_column(ForeignKey("students.id"))
    pdf_path: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(30), default="graded")


class ExtractedPage(Base):
    __tablename__ = "extracted_pages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    submission_id: Mapped[int] = mapped_column(ForeignKey("submissions.id"))
    page_number: Mapped[int] = mapped_column(Integer)
    image_path: Mapped[str] = mapped_column(Text)
    is_scanned: Mapped[bool] = mapped_column(Boolean, default=False)
    ocr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)


class ExtractedAnswer(Base):
    __tablename__ = "extracted_answers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    submission_id: Mapped[int] = mapped_column(ForeignKey("submissions.id"))
    question_number: Mapped[str] = mapped_column(String(20))
    answer_text: Mapped[str] = mapped_column(Text)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    bboxes_json: Mapped[list | None] = mapped_column(JSON, nullable=True)
    segmentation_uncertain: Mapped[bool] = mapped_column(Boolean, default=False)


class Evaluation(Base):
    __tablename__ = "evaluations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    submission_id: Mapped[int] = mapped_column(ForeignKey("submissions.id"))
    question_number: Mapped[str] = mapped_column(String(20))
    criterion_id: Mapped[str] = mapped_column(String(30))
    criterion_text: Mapped[str] = mapped_column(Text)
    max_marks: Mapped[float] = mapped_column(Float)
    ai_marks: Mapped[float] = mapped_column(Float)
    final_marks: Mapped[float] = mapped_column(Float)
    score_level: Mapped[int] = mapped_column(Integer)
    confidence: Mapped[float] = mapped_column(Float)
    review_required: Mapped[bool] = mapped_column(Boolean, default=False)
    review_reasons: Mapped[list | None] = mapped_column(JSON, nullable=True)
    evidence_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    justification: Mapped[str] = mapped_column(Text)
    model_version: Mapped[str] = mapped_column(String(120))


class InstructorReview(Base):
    __tablename__ = "instructor_reviews"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evaluation_id: Mapped[int] = mapped_column(ForeignKey("evaluations.id"))
    reviewer: Mapped[str] = mapped_column(String(100))
    previous_marks: Mapped[float] = mapped_column(Float)
    new_marks: Mapped[float] = mapped_column(Float)
    reason: Mapped[str] = mapped_column(Text)
    reviewed_at: Mapped[dt.datetime] = mapped_column(DateTime, default=lambda: dt.datetime.now(dt.timezone.utc))


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity: Mapped[str] = mapped_column(String(60))
    entity_id: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(60))
    actor: Mapped[str] = mapped_column(String(100))
    detail_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=lambda: dt.datetime.now(dt.timezone.utc))


def get_engine(db_url: str | None = None):
    url = db_url or os.environ.get("GRADEAI_DB_URL")
    if not url:
        db_path = DATA_DIR / "app" / "gradeai.sqlite"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{db_path.as_posix()}"
    return create_engine(url, future=True)


def init_db(db_url: str | None = None):
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)
    return engine


def make_session(db_url: str | None = None) -> Session:
    engine = init_db(db_url)
    return sessionmaker(bind=engine, future=True)()


def record_override(
    session: Session,
    evaluation_id: int,
    new_marks: float,
    reviewer: str,
    reason: str,
) -> Evaluation:
    """Update `final_marks` while preserving original `ai_marks` and recording an audit trail."""
    ev = session.get(Evaluation, evaluation_id)
    if ev is None:
        raise KeyError(f"Evaluation {evaluation_id} not found")
    prev = float(ev.final_marks)
    ev.final_marks = max(0.0, min(float(new_marks), float(ev.max_marks)))
    ev.review_required = False
    # The student-facing feedback must show the instructor's recorded decision, not only the
    # model's original proposal. Appended (never replaced) so the AI's reasoning stays visible.
    ev.justification = (
        f"{ev.justification or ''} Instructor review by {reviewer}: final mark "
        f"{ev.final_marks:.2f}/{float(ev.max_marks):.2f} (was {prev:.2f}). Reason: {reason}"
    ).strip()

    session.add(
        InstructorReview(
            evaluation_id=evaluation_id,
            reviewer=reviewer,
            previous_marks=prev,
            new_marks=ev.final_marks,
            reason=reason,
        )
    )
    session.add(
        AuditLog(
            entity="evaluations",
            entity_id=evaluation_id,
            action="override_marks",
            actor=reviewer,
            detail_json={"previous_marks": prev, "new_marks": ev.final_marks, "reason": reason},
        )
    )
    session.commit()
    return ev
