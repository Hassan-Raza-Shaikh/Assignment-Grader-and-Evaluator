"""Page 3: Batch submission intake, segmentation, and hybrid grading."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st
from sqlalchemy import select
from transformers import AutoTokenizer

from state import get_db_session, get_latest_rubric, get_trust_defaults, list_assignments, list_trained_runs
from gradeai.db.models import Assignment, Evaluation, ExtractedAnswer, ExtractedPage, Student, Submission
from gradeai.documents import extract, run_ocr, segment_answers
from gradeai.grading.engine import GradingEngine
from gradeai.models.grader import build_model
from gradeai.utils.config import load_config
from gradeai.utils.paths import DATA_DIR, ROOT

st.set_page_config(page_title="3. Submissions & Grading", layout="wide")
st.title("3. Batch Submissions & Grading")

assignments = list_assignments()
if not assignments:
    st.info("No assignments found yet. Complete Pages 1 and 2 first.")
    st.stop()

asn_map = {f"{a['id']}: {a['title']} ({a['status']})": a["id"] for a in assignments}
selected_label = st.selectbox("Select Assignment", list(asn_map.keys()))
asn_id = asn_map[selected_label]

rubric = get_latest_rubric(asn_id)
if rubric is None or rubric.get("status") != "approved":
    st.error("Grading is blocked until the instructor approves a rubric on Page 2.")
    st.stop()

runs = list_trained_runs()
trust_defaults = get_trust_defaults()
model_choices = runs + ["[Demo fallback: untrained MiniLM head — NOT for real grading]"]
chosen_model = st.selectbox("Select Grading Model Checkpoint", model_choices)
c1, c2 = st.columns(2)
temperature = c1.number_input("Calibration Temperature T", min_value=0.1, value=float(trust_defaults["temperature"]), step=0.05)
conf_thresh = c2.slider("Auto-Accept Confidence Threshold", min_value=0.1, max_value=0.99, value=float(trust_defaults["threshold"]), step=0.02)

uploads = st.file_uploader("Upload student submission PDFs", type=["pdf"], accept_multiple_files=True)
roster_file = st.file_uploader("Optional roster CSV (columns: filename, student_identifier)", type=["csv"])
use_demo = st.checkbox("Include built-in synthetic demo submissions (S001, S002)", value=(len(uploads) == 0))

roster_map: dict[str, str] = {}
if roster_file is not None:
    r_df = pd.read_csv(roster_file)
    roster_map = dict(zip(r_df["filename"].astype(str), r_df["student_identifier"].astype(str)))

pdf_items: list[tuple[str, Path]] = []
if uploads:
    sub_dir = DATA_DIR / "app" / "uploads" / "submissions"
    sub_dir.mkdir(parents=True, exist_ok=True)
    for up in uploads:
        p = sub_dir / up.name
        p.write_bytes(up.read())
        sid = roster_map.get(up.name, p.stem)
        pdf_items.append((sid, p))
elif use_demo:
    pdf_items = [
        ("S001", ROOT / "sample_data" / "synthetic_submission_s001.pdf"),
        ("S002", ROOT / "sample_data" / "synthetic_submission_s002.pdf"),
    ]

if st.button("Run Batch Grading", type="primary", disabled=len(pdf_items) == 0):
    with st.spinner("Loading grading engine and evaluating submissions..."):
        if chosen_model.startswith("[Demo fallback"):
            cfg = load_config("experiments/baseline_minilm.yaml")
            model = build_model(cfg)
            tok = AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"])
            engine = GradingEngine(
                model=model,
                tokenizer=tok,
                cfg=cfg,
                temperature=temperature,
                confidence_threshold=conf_thresh,
                model_version="untrained_demo_fallback",
            )
        else:
            engine = GradingEngine.from_run_dir(
                chosen_model,
                temperature=temperature,
                confidence_threshold=conf_thresh,
            )

        questions = rubric["questions"]
        total_flagged = 0
        total_evals = 0

        with get_db_session() as session:
            for stu_ident, pdf_p in pdf_items:
                stu = session.scalar(select(Student).where(Student.student_identifier == stu_ident))
                if stu is None:
                    stu = Student(student_identifier=stu_ident)
                    session.add(stu)
                    session.flush()

                sub = Submission(assignment_id=asn_id, student_id=stu.id, pdf_path=str(pdf_p), status="graded")
                session.add(sub)
                session.flush()

                pages = extract(pdf_p)
                page_ocr_confs = []
                for pg in pages:
                    ocr_conf = None
                    if pg["is_scanned"]:
                        ocr_res = run_ocr(pg["image_path"])
                        ocr_conf = float(ocr_res["mean_confidence"])
                        page_ocr_confs.append(ocr_conf)
                        if ocr_res["text"]:
                            pg["text"] = ocr_res["text"]
                            pg["blocks"] = [{"block_no": 0, "bbox": [0.0, 0.0, pg["width"], pg["height"]], "text": ocr_res["text"]}]
                    session.add(
                        ExtractedPage(
                            submission_id=sub.id,
                            page_number=pg["page_number"],
                            image_path=pg["image_path"],
                            is_scanned=pg["is_scanned"],
                            ocr_confidence=ocr_conf,
                        )
                    )

                mean_ocr = (sum(page_ocr_confs) / len(page_ocr_confs)) if page_ocr_confs else None
                segmented = segment_answers(pages, questions)
                for ans, q in zip(segmented, questions):
                    session.add(
                        ExtractedAnswer(
                            submission_id=sub.id,
                            question_number=ans["question_id"],
                            answer_text=ans["answer_text"],
                            page_number=ans["page_number"],
                            bboxes_json=ans["bboxes"],
                            segmentation_uncertain=ans["segmentation_uncertain"],
                        )
                    )
                    crit_evals = engine.grade(ans, q, rubric, ocr_confidence=mean_ocr)
                    for ce in crit_evals:
                        total_evals += 1
                        if ce.review_required:
                            total_flagged += 1
                        session.add(
                            Evaluation(
                                submission_id=sub.id,
                                question_number=ce.question_id,
                                criterion_id=ce.rubric_criterion_id,
                                criterion_text=ce.rubric_criterion,
                                max_marks=ce.max_marks,
                                ai_marks=ce.ai_marks,
                                final_marks=ce.ai_marks,
                                score_level=ce.score_level,
                                confidence=ce.confidence,
                                review_required=ce.review_required,
                                review_reasons=ce.review_reasons,
                                evidence_json={
                                    "page_number": ce.page_number,
                                    "image_path": ce.image_path,
                                    "evidence_span": ce.evidence_span,
                                    "verifier_result": ce.verifier_result,
                                },
                                justification=ce.justification,
                                model_version=ce.model_version,
                            )
                        )
            asn_db = session.get(Assignment, asn_id)
            if asn_db:
                asn_db.status = "graded"
            session.commit()

        st.success(f"Graded {len(pdf_items)} submissions ({total_evals} criterion evaluations; {total_flagged} flagged for review).")
