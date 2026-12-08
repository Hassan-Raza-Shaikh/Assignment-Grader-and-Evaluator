"""Shared database/session helpers for the Classify Streamlit prototype."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import select

from gradeai.db.models import (
    Assignment,
    AuditLog,
    Evaluation,
    Question,
    RubricVersion,
    Student,
    Submission,
    make_session,
)
from gradeai.utils.paths import DATA_DIR, RESULTS_DIR, ROOT


def get_db_session():
    return make_session()


def save_assignment_to_db(
    assignment_key: str,
    title: str,
    assignment_file: str,
    questions: list[dict[str, Any]],
) -> int:
    """Persist an assignment and its extracted questions in SQLite, returning assignment_id."""
    with get_db_session() as session:
        existing = session.scalar(select(Assignment).where(Assignment.assignment_key == assignment_key))
        if existing is not None:
            return existing.id

        total_m = sum(float(q.get("max_marks", 0.0)) for q in questions)
        asn = Assignment(
            assignment_key=assignment_key,
            title=title,
            assignment_file=assignment_file,
            total_marks=total_m,
            status="setup",
        )
        session.add(asn)
        session.flush()
        for q in questions:
            session.add(
                Question(
                    assignment_id=asn.id,
                    question_number=str(q["question_id"]),
                    question_text=str(q["question_text"]),
                    max_marks=float(q["max_marks"]),
                    question_type=str(q.get("question_type", "theory")),
                )
            )
        session.commit()
        return asn.id


def list_assignments() -> list[dict[str, Any]]:
    with get_db_session() as session:
        rows = session.scalars(select(Assignment).order_by(Assignment.id.desc())).all()
        return [
            {
                "id": a.id,
                "assignment_key": a.assignment_key,
                "title": a.title,
                "total_marks": a.total_marks,
                "status": a.status,
            }
            for a in rows
        ]


def get_latest_rubric(assignment_id: int) -> dict[str, Any] | None:
    with get_db_session() as session:
        rv = session.scalar(
            select(RubricVersion)
            .where(RubricVersion.assignment_id == assignment_id)
            .order_by(RubricVersion.id.desc())
        )
        return rv.rubric_json if rv is not None else None


# Preferred first: the fine-tuned family (DECISIONS D7), then the frozen family (D6).
TRUST_SUMMARY_PATHS = [
    RESULTS_DIR / "summary" / "finetune" / "trust_summary.json",
    RESULTS_DIR / "summary" / "trust_summary.json",
]


def get_trust_defaults() -> dict[str, Any]:
    """Load the final model's run_id with ITS calibrated temperature and review threshold.

    Uses the first trust summary whose model weights exist on this machine. The temperature and
    threshold were fitted on validation for that one model, so they must never be mixed across
    summaries. Results folders are git-ignored, so a summary can name a run trained elsewhere.
    """
    for trust_path in TRUST_SUMMARY_PATHS:
        if not trust_path.exists():
            continue
        try:
            data = json.loads(trust_path.read_text(encoding="utf-8"))
            run_id = data.get("final_run_id")
            if run_id and (RESULTS_DIR / run_id / "model.pt").exists():
                return {
                    "final_run_id": run_id,
                    "temperature": float(data.get("temperature", 1.0)),
                    "threshold": float(data.get("threshold", 0.70)),
                    "source": str(trust_path.relative_to(ROOT)),
                }
        except Exception:
            continue
    return {"final_run_id": None, "temperature": 1.0, "threshold": 0.70, "source": None}


def list_trained_runs() -> list[str]:
    if not RESULTS_DIR.exists():
        return []
    runs = []
    for p in sorted(RESULTS_DIR.iterdir()):
        if p.is_dir() and (p / "model.pt").exists() and (p / "config.yaml").exists():
            runs.append(str(p))
    final_id = get_trust_defaults().get("final_run_id")
    if final_id:
        runs.sort(key=lambda r: (0 if Path(r).name == final_id else 1, r))
    return runs


def get_evaluations_for_assignment(assignment_id: int) -> list[dict[str, Any]]:
    with get_db_session() as session:
        stmt = (
            select(Evaluation, Submission, Student)
            .join(Submission, Evaluation.submission_id == Submission.id)
            .join(Student, Submission.student_id == Student.id)
            .where(Submission.assignment_id == assignment_id)
            .order_by(Student.student_identifier, Evaluation.question_number, Evaluation.criterion_id)
        )
        out = []
        for ev, sub, stu in session.execute(stmt).all():
            out.append(
                {
                    "evaluation_id": ev.id,
                    "submission_id": sub.id,
                    "student_identifier": stu.student_identifier,
                    "question_number": ev.question_number,
                    "criterion_id": ev.criterion_id,
                    "criterion_text": ev.criterion_text,
                    "max_marks": ev.max_marks,
                    "ai_marks": ev.ai_marks,
                    "final_marks": ev.final_marks,
                    "score_level": ev.score_level,
                    "confidence": ev.confidence,
                    "review_required": ev.review_required,
                    "review_reasons": ev.review_reasons or [],
                    "evidence_json": ev.evidence_json or {},
                    "justification": ev.justification,
                    "model_version": ev.model_version,
                }
            )
        return out
