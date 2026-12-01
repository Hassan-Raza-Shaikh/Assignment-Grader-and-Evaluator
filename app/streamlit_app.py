"""GradeAI prototype (Streamlit). Run: streamlit run app/streamlit_app.py

Planned pages (Phase 6), each a file in app/pages/:
  1. Assignment setup: upload assignment PDF, review extracted questions
  2. Rubric: draft (optional LLM), edit, approve; grading is blocked until approved
  3. Submissions: upload PDFs, map to roster, run batch grading
  4. Review queue: low-confidence / flagged evaluations, override with a reason (audit trail)
  5. Results: marksheet export, feedback PDFs, class analytics
"""

import streamlit as st

st.set_page_config(page_title="GradeAI", layout="wide")
st.title("GradeAI")
st.info("Prototype not built yet. See docs/STATUS.md, Phase 6.")
