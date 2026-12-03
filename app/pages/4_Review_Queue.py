"""Page 4: Human review queue & instructor mark overrides with full audit trail."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from state import get_db_session, get_evaluations_for_assignment, list_assignments
from gradeai.db.models import record_override

st.set_page_config(page_title="4. Review Queue", layout="wide")
st.title("4. Human Review Queue & Overrides")

assignments = list_assignments()
if not assignments:
    st.info("No assignments found yet.")
    st.stop()

asn_map = {f"{a['id']}: {a['title']}": a["id"] for a in assignments}
selected_label = st.selectbox("Select Assignment", list(asn_map.keys()))
asn_id = asn_map[selected_label]

evals = get_evaluations_for_assignment(asn_id)
if not evals:
    st.info("No evaluations recorded for this assignment yet. Run Page 3 first.")
    st.stop()

only_flagged = st.checkbox("Show only items flagged for review", value=True)
filtered = [e for e in evals if e["review_required"]] if only_flagged else evals
st.caption(f"Showing {len(filtered)} of {len(evals)} criterion evaluations.")

reviewer_name = st.text_input("Reviewer Name", value="Instructor")

for ev in filtered:
    header = (
        f"Student {ev['student_identifier']} | {ev['question_number']} ({ev['criterion_id']}) — "
        f"Final: {ev['final_marks']:.2f}/{ev['max_marks']:.2f} (AI: {ev['ai_marks']:.2f}, Conf: {ev['confidence']:.2f})"
    )
    with st.expander(header, expanded=ev["review_required"]):
        c_left, c_right = st.columns([3, 2])
        evid = ev["evidence_json"] or {}
        with c_left:
            st.markdown(f"**Criterion:** {ev['criterion_text']}")
            st.markdown(f"**Extracted Student Answer (Page {evid.get('page_number')}):**")
            st.code(evid.get("evidence_span") or "[Empty]", language="text")
            if evid.get("verifier_result"):
                st.json(evid["verifier_result"])
            if ev["review_reasons"]:
                st.warning("Review triggers: " + "; ".join(ev["review_reasons"]))
            st.info(ev["justification"])

        with c_right:
            img_p = evid.get("image_path")
            if img_p and Path(img_p).exists():
                st.image(img_p, caption=f"Preserved Page Evidence (Page {evid.get('page_number')})", use_container_width=True)

            new_m = st.number_input(
                "Override / Final Marks",
                min_value=0.0,
                max_value=float(ev["max_marks"]),
                value=float(ev["final_marks"]),
                step=0.25,
                key=f"mk_{ev['evaluation_id']}",
            )
            reason = st.text_input(
                "Override / Approval Reason",
                value="Verified by instructor",
                key=f"rsn_{ev['evaluation_id']}",
            )
            if st.button("Save Final Mark", key=f"btn_{ev['evaluation_id']}"):
                with get_db_session() as session:
                    record_override(
                        session=session,
                        evaluation_id=ev["evaluation_id"],
                        new_marks=new_m,
                        reviewer=reviewer_name,
                        reason=reason,
                    )
                st.success("Saved override and updated audit log.")
                st.rerun()
