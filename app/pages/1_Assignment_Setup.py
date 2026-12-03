"""Page 1: Assignment setup — upload assignment PDF (or load synthetic demo) and extract questions."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from state import list_assignments, save_assignment_to_db
from gradeai.documents import extract, parse_questions
from gradeai.utils.paths import DATA_DIR, ROOT

st.set_page_config(page_title="1. Assignment Setup", layout="wide")
st.title("1. Assignment Setup")

upload = st.file_uploader("Upload assignment PDF", type=["pdf"])
use_demo = st.button("Load Synthetic Demo Assignment (sample_data/synthetic_assignment.pdf)")

pdf_path: Path | None = None
if upload is not None:
    up_dir = DATA_DIR / "app" / "uploads" / "assignments"
    up_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = up_dir / upload.name
    pdf_path.write_bytes(upload.read())
elif use_demo:
    pdf_path = ROOT / "sample_data" / "synthetic_assignment.pdf"

if pdf_path is not None and pdf_path.exists():
    pages = extract(pdf_path)
    questions = parse_questions(pages)
    st.session_state["setup_pdf_path"] = str(pdf_path)
    st.session_state["setup_pages"] = pages
    st.session_state["setup_questions"] = questions

if "setup_questions" in st.session_state:
    questions = st.session_state["setup_questions"]
    st.subheader(f"Extracted {len(questions)} Questions")
    title = st.text_input("Assignment Title", value=Path(st.session_state["setup_pdf_path"]).stem)
    key = st.text_input("Assignment Key (unique ID)", value=Path(st.session_state["setup_pdf_path"]).stem.upper())

    edited_questions = []
    for i, q in enumerate(questions):
        with st.expander(f"{q['question_id']} — {q['question_text'][:80]}", expanded=True):
            q_text = st.text_area("Question text", value=q["question_text"], key=f"qt_{i}")
            c1, c2 = st.columns(2)
            q_type = c1.selectbox(
                "Question type",
                ["theory", "math", "code", "diagram"],
                index=["theory", "math", "code", "diagram"].index(q.get("question_type", "theory")),
                key=f"qtype_{i}",
            )
            max_m = c2.number_input("Max marks", min_value=0.5, value=float(q.get("max_marks", 5.0)), step=0.5, key=f"qm_{i}")
            edited_questions.append({**q, "question_text": q_text, "question_type": q_type, "max_marks": max_m})

    if st.button("Save Assignment to Database", type="primary"):
        asn_id = save_assignment_to_db(key, title, st.session_state["setup_pdf_path"], edited_questions)
        st.session_state["active_assignment_id"] = asn_id
        st.success(f"Saved assignment (DB ID={asn_id}). Proceed to Page 2: Rubric Approval.")

existing = list_assignments()
if existing:
    st.subheader("Saved Assignments")
    st.dataframe(existing, use_container_width=True)
