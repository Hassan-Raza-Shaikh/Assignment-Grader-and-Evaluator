"""End-to-end integration tests for Phase 6: PDF parsing, segmentation, engine, DB, reporting."""

import json

import openpyxl
import pandas as pd
import pytest
from sqlalchemy import select
from transformers import AutoTokenizer

from gradeai.db.models import AuditLog, Evaluation, InstructorReview, Student, Submission, make_session, record_override
from gradeai.documents import extract, parse_questions, segment_answers, word_error_rate
from gradeai.grading import GradingEngine, draft_rubric, validate_rubric
from gradeai.models.grader import build_model
from gradeai.reporting import compute_class_analytics, export_marksheet, export_student_feedback_pdf
from gradeai.utils.config import load_config
from gradeai.utils.paths import ROOT


def test_pdf_extract_parse_segment_and_rubric(tmp_path):
    asn_pdf = ROOT / "sample_data" / "synthetic_assignment.pdf"
    sub_pdf = ROOT / "sample_data" / "synthetic_submission_s001.pdf"

    asn_pages = extract(asn_pdf, out_dir=tmp_path / "asn_pages")
    assert len(asn_pages) >= 1 and (tmp_path / "asn_pages" / "page_001.png").exists()

    questions = parse_questions(asn_pages)
    assert [q["question_id"] for q in questions] == ["Q1", "Q2", "Q3"]
    assert questions[1]["question_type"] == "math"

    rubric = draft_rubric("SYNTH_TEST", questions)
    validate_rubric(rubric)
    assert rubric["status"] == "draft"

    sub_pages = extract(sub_pdf, out_dir=tmp_path / "sub_pages")
    segmented = segment_answers(sub_pages, questions)
    assert len(segmented) == 3
    assert "LIFO" in segmented[0]["answer_text"]
    assert "(x - 1)(x + 1)" in segmented[1]["answer_text"]
    assert word_error_rate("hello world", "hello there") == 0.5


def test_grading_engine_requires_approval_db_audit_and_exports(tmp_path):
    cfg = load_config("experiments/baseline_minilm.yaml")
    model = build_model(cfg)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"])
    engine = GradingEngine(model=model, tokenizer=tok, cfg=cfg, confidence_threshold=0.99, model_version="test_v0")

    rubric = json.loads((ROOT / "sample_data" / "synthetic_rubric.json").read_text(encoding="utf-8"))
    q2 = rubric["questions"][1]
    ans = {"question_id": "Q2", "answer_text": "(x - 1)(x + 1)", "page_number": 1, "image_path": None, "segmentation_uncertain": False}

    # Must refuse draft rubric
    with pytest.raises(ValueError, match="approved"):
        engine.grade(ans, q2, rubric)

    rubric["status"] = "approved"
    evals = engine.grade(ans, q2, rubric)
    assert len(evals) == 1
    ev = evals[0]
    assert ev.verifier_result is not None and ev.verifier_result["equivalent"] is True
    assert ev.review_required is True  # threshold=0.99 forces review trigger
    assert "Deterministic math check" in ev.justification

    # Persist to SQLite and override with audit trail
    db_url = f"sqlite:///{(tmp_path / 'test.sqlite').as_posix()}"
    with make_session(db_url) as session:
        stu = Student(student_identifier="S001")
        session.add(stu)
        session.flush()
        sub = Submission(assignment_id=1, student_id=stu.id, pdf_path="sample.pdf", status="graded")
        session.add(sub)
        session.flush()
        row = Evaluation(
            submission_id=sub.id,
            question_number=ev.question_id,
            criterion_id=ev.rubric_criterion_id,
            criterion_text=ev.rubric_criterion,
            max_marks=ev.max_marks,
            ai_marks=ev.ai_marks,
            final_marks=ev.ai_marks,
            score_level=ev.score_level,
            confidence=ev.confidence,
            review_required=ev.review_required,
            review_reasons=ev.review_reasons,
            evidence_json={"page_number": 1},
            justification=ev.justification,
            model_version=ev.model_version,
        )
        session.add(row)
        session.commit()
        ev_id = row.id

        updated = record_override(session, ev_id, new_marks=4.0, reviewer="Dr. Khan", reason="SymPy confirmed equivalent")
        assert updated.final_marks == 4.0 and updated.ai_marks == ev.ai_marks
        assert "Instructor review by Dr. Khan" in updated.justification
        assert "SymPy confirmed equivalent" in updated.justification
        assert len(session.scalars(select(InstructorReview)).all()) == 1
        assert len(session.scalars(select(AuditLog)).all()) == 1

    export_rows = [
        {
            "student_identifier": "S001",
            "question_number": "Q2",
            "criterion_id": "C1",
            "max_marks": 4.0,
            "ai_marks": ev.ai_marks,
            "final_marks": 4.0,
            "score_level": ev.score_level,
            "confidence": ev.confidence,
            "review_required": False,
            "review_reasons": [],
            "justification": ev.justification,
        }
    ]
    xlsx = export_marksheet(export_rows, tmp_path / "marksheet.xlsx")
    wb = openpyxl.load_workbook(xlsx)
    assert "Summary" in wb.sheetnames and "Criterion_Details" in wb.sheetnames

    pdf = export_student_feedback_pdf("S001", "Demo Assignment", export_rows, tmp_path / "S001.pdf")
    assert pdf.exists() and pdf.stat().st_size > 500

    stats = compute_class_analytics(export_rows)
    assert stats["num_students"] == 1 and stats["class_mean"] == 4.0
