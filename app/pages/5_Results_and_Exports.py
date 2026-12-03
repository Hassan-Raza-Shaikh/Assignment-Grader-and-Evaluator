"""Page 5: Class analytics, consolidated Excel marksheet, and per-student feedback PDFs."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from state import get_evaluations_for_assignment, list_assignments
from gradeai.reporting import compute_class_analytics, export_marksheet, export_student_feedback_pdf
from gradeai.utils.paths import DATA_DIR

st.set_page_config(page_title="5. Results & Exports", layout="wide")
st.title("5. Results, Analytics & Exports")

assignments = list_assignments()
if not assignments:
    st.info("No assignments found yet.")
    st.stop()

asn_map = {f"{a['id']}: {a['title']}": a for a in assignments}
selected_label = st.selectbox("Select Assignment", list(asn_map.keys()))
asn = asn_map[selected_label]
asn_id = asn["id"]

evals = get_evaluations_for_assignment(asn_id)
if not evals:
    st.info("No evaluations recorded yet. Run Page 3 first.")
    st.stop()

analytics = compute_class_analytics(evals)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Students Graded", analytics["num_students"])
c2.metric("Class Average", f"{analytics['class_mean']:.2f}")
c3.metric("Class Std Dev", f"{analytics['class_std']:.2f}")
c4.metric("Pending Review", f"{analytics['review_queue_count']} ({analytics['review_queue_pct']}%)")

st.subheader("Student Totals")
st.dataframe(analytics["student_totals"], use_container_width=True)

st.subheader("Question-wise Performance")
st.dataframe(analytics["question_summary"], use_container_width=True)
if analytics["top_review_reasons"]:
    st.subheader("Review Trigger Breakdown")
    st.bar_chart(pd.Series(analytics["top_review_reasons"]))

export_dir = DATA_DIR / "app" / "exports" / f"asn_{asn_id}"
xlsx_path = export_marksheet(evals, export_dir / "marksheet.xlsx")
st.download_button(
    "Download Consolidated Marksheet (.xlsx)",
    data=xlsx_path.read_bytes(),
    file_name=f"{asn['assignment_key']}_marksheet.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

st.subheader("Per-Student Feedback PDFs")
students = sorted({e["student_identifier"] for e in evals})
for stu in students:
    stu_evals = [e for e in evals if e["student_identifier"] == stu]
    pdf_path = export_student_feedback_pdf(stu, asn["title"], stu_evals, export_dir / f"feedback_{stu}.pdf")
    st.download_button(
        f"Download Feedback PDF — {stu}",
        data=pdf_path.read_bytes(),
        file_name=f"{asn['assignment_key']}_{stu}_feedback.pdf",
        mime="application/pdf",
        key=f"dl_{stu}",
    )
