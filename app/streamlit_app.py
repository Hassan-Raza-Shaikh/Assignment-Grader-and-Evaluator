"""Classify prototype (Streamlit). Run: streamlit run app/streamlit_app.py

5-page instructor workflow:
  1. Assignment Setup: upload assignment PDF, review extracted questions
  2. Rubric Approval: draft, edit, and approve rubric (grading blocked until approved)
  3. Submissions & Grading: upload student PDFs, map roster, run GradingEngine
  4. Review Queue: inspect flagged items + page evidence, override marks (audit trail)
  5. Results & Exports: class analytics, consolidated Excel marksheet, feedback PDFs
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from state import list_assignments, list_trained_runs

st.set_page_config(page_title="Classify — Assisted Grading", layout="wide")
st.title("Classify — Explainable, Rubric-Aware Grading Assistant")
st.caption("AI341 Deep Neural Networks Prototype · Human-in-the-loop grading (trained DL scorer + SymPy/Docker verifiers)")

col1, col2, col3 = st.columns(3)
assignments = list_assignments()
runs = list_trained_runs()
col1.metric("Assignments in DB", len(assignments))
col2.metric("Trained Model Runs", len(runs))
col3.metric("Workflow Pages", "5")

st.markdown(
    """
### How to run the grading workflow
Use the left sidebar to step through the 5 pages in order:
1. **Assignment Setup** — Upload an assignment PDF (or load the built-in synthetic demo) and review extracted questions.
2. **Rubric Approval** — Draft/edit criteria, max marks, and deterministic verifiers, then click **Approve Rubric**.
3. **Submissions & Grading** — Upload student PDFs, map student IDs, select a trained checkpoint, and run batch grading.
4. **Review Queue** — Inspect flagged/low-confidence answers alongside original page images and override marks with a reason.
5. **Results & Exports** — View class analytics and export the consolidated `.xlsx` marksheet and per-student `.pdf` reports.
"""
)

if not runs:
    st.warning(
        "No trained model checkpoints found under `experiments/results/` yet. "
        "Page 3 still supports an explicitly labelled untrained MiniLM demo fallback for UI testing; "
        "run `notebooks/02_baseline_training.ipynb` on Colab GPU to generate trained weights."
    )
