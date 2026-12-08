"""GradeAI marking app (DECISIONS D9). Run:  streamlit run webapp/app.py

Steps: 1 Rubric -> 2 Submissions -> 3 Grade -> 4 Review & export.
Everything runs on this computer: page images go to a local Ollama model, never to the internet.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from gradeai.marking.feedback import write_feedback_zip
from gradeai.marking.ingest import (IMAGE_EXT, PDF_EXT, find_submissions, render_file, render_submission,
                                    looks_like_paper_or_key, skipped_files)
from gradeai.marking.llm import DEFAULT_MODEL, LLMError, list_local_models
from gradeai.marking.review import Run, list_runs
from gradeai.marking.rubric import (RUBRIC_COLUMNS, draft_rubric, load_rubric, rows_to_rubric, rubric_from_text,
                                    rubric_to_rows, save_rubric)
from gradeai.marking.run import WORK_DIR, run_batch

st.set_page_config(page_title="GradeAI", page_icon="📝", layout="wide")
ss = st.session_state
ss.setdefault("rubric_rows", [])
ss.setdefault("rubric", None)
ss.setdefault("subs", None)
ss.setdefault("folder", "")

PAGES_CACHE = WORK_DIR / "cache" / "pages"
RUBRIC_DIR = WORK_DIR / "rubrics"
VISION_HINTS = ("vl", "vision", "mistral-small3", "gemma3", "llava", "minicpm")


# ---------------- helpers ----------------

def save_uploads(files, dest: Path) -> Path:
    """Save uploaded files (zip archives are unpacked safely) and return the folder."""
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        target = dest / Path(f.name).name
        target.write_bytes(f.getbuffer())
        if target.suffix.lower() == ".zip":
            with zipfile.ZipFile(target) as z:
                for m in z.infolist():
                    out = (dest / m.filename).resolve()
                    if dest.resolve() in out.parents and not m.is_dir():
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_bytes(z.read(m))
            target.unlink()
    return dest


def pick_folder() -> str:
    """Native macOS folder picker (the app runs on this computer, so this opens here)."""
    if sys.platform != "darwin":
        return ""
    r = subprocess.run(["osascript", "-e", 'POSIX path of (choose folder with prompt "Choose the submissions folder")'],
                       capture_output=True, text=True)
    return r.stdout.strip()


def render_uploaded(files, sub: str) -> list[Path]:
    folder = save_uploads(files, WORK_DIR / "uploads" / f"{datetime.now():%Y%m%d-%H%M%S}_{sub}")
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in PDF_EXT | IMAGE_EXT)
    return [pg for p in paths for pg in render_file(p, PAGES_CACHE / f"_{sub}")]


# ---------------- sidebar ----------------

with st.sidebar:
    st.title("📝 GradeAI")
    st.caption("Handwritten assignment marking · runs locally")
    try:
        vision = [m for m in list_local_models() if any(h in m for h in VISION_HINTS)]
        # Instruct / non-thinking models first: thinking variants reason at length before every answer.
        vision.sort(key=lambda m: (0 if ("instruct" in m or "mistral" in m) else 1, m))
        if vision:
            default = vision.index(DEFAULT_MODEL) if DEFAULT_MODEL in vision else 0
            model = st.selectbox("Vision model", vision, index=default,
                                 help="Local models that can read images. Bigger = better reading and judgement, slower.")
            if model.startswith("qwen3-vl") and "instruct" not in model:
                st.caption("⚠️ This is a 'thinking' version: much slower. Prefer an -instruct model.")
            st.success("Local model server is running")
        else:
            model = None
            st.warning("No local vision model installed yet. In Terminal run:\n\n`ollama pull qwen3-vl:8b`")
    except LLMError as exc:
        model = None
        st.error(str(exc))
    second = st.toggle("Trained-model second opinion", value=True,
                       help="The course's trained neural scorer re-scores every answer and flags big disagreements.")
    consistency = st.toggle("Cross-student consistency check", value=True)
    st.divider()
    st.caption("Student work stays on this computer. Results are saved under data/marking/.")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Rubric", "2 · Submissions", "3 · Grade", "4 · Review & export"])

# ---------------- 1. rubric ----------------

with tab1:
    st.subheader("Rubric")
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Draft from the question paper**")
        paper = st.file_uploader("Question paper (PDF or images)", type=["pdf", "png", "jpg", "jpeg", "heic", "heif"],
                                 accept_multiple_files=True, key="paper")
        key = st.file_uploader("Answer key / marking guide (optional)", type=["pdf", "png", "jpg", "jpeg", "heic", "heif"],
                               accept_multiple_files=True, key="key")
        instr = st.text_area("Instructions for the marker (optional)",
                             placeholder="e.g. Ignore spelling. Accept any valid algorithm. Method marks count.")
        if st.button("Draft rubric", type="primary", disabled=not paper or not model):
            with st.spinner(f"Reading the question paper with {model}…"):
                try:
                    r = draft_rubric(render_uploaded(paper, "paper"), render_uploaded(key, "key") if key else [],
                                     instructions=instr, model=model)
                    r.notes = (instr + " " + r.notes).strip()
                    ss.rubric_rows, ss.rubric_notes, ss.rubric = rubric_to_rows(r), r.notes, None
                except LLMError as exc:
                    st.error(str(exc))
    with right:
        st.markdown("**…or use your own marking scheme**")
        scheme = st.text_area("Paste your rubric / marking scheme", height=150)
        if st.button("Structure my scheme", disabled=not scheme.strip() or not model):
            with st.spinner("Structuring your scheme…"):
                try:
                    r = rubric_from_text(scheme, model=model)
                    ss.rubric_rows, ss.rubric_notes, ss.rubric = rubric_to_rows(r), r.notes, None
                except LLMError as exc:
                    st.error(str(exc))
        saved = sorted(RUBRIC_DIR.glob("*.json"), reverse=True) if RUBRIC_DIR.exists() else []
        pick = st.selectbox("…or load a saved rubric", ["—"] + [p.name for p in saved])
        if pick != "—" and st.button("Load"):
            r = load_rubric(RUBRIC_DIR / pick)
            ss.rubric_rows, ss.rubric_notes, ss.rubric = rubric_to_rows(r), r.notes, (r if r.approved else None)
            ss.rubric_title = r.title

    st.divider()
    st.markdown("**Edit, then approve.** One row per criterion. Criteria marks must add up to each question's max marks.")
    if not ss.rubric_rows:
        ss.rubric_rows = [dict(question="1", question_text="", max_marks=0.0, criterion="C1",
                               criterion_marks=0.0, criterion_description="", model_answer="")]
    edited = st.data_editor(pd.DataFrame(ss.rubric_rows, columns=RUBRIC_COLUMNS), num_rows="dynamic",
                            use_container_width=True, key="rubric_editor",
                            column_config={"question_text": st.column_config.TextColumn(width="large"),
                                           "criterion_description": st.column_config.TextColumn(width="large"),
                                           "model_answer": st.column_config.TextColumn(width="large")})
    notes = st.text_input("General marking notes", value=ss.get("rubric_notes", ""))
    title = st.text_input("Assignment name", value=ss.get("rubric_title", ""))
    rubric, problems = rows_to_rubric(edited.to_dict("records"), title=title, notes=notes)
    c1, c2 = st.columns([1, 3])
    if problems:
        c2.warning("Fix before approving:\n\n" + "\n".join(f"- {p}" for p in problems))
    else:
        c2.info(f"{len(rubric.questions)} parts · {rubric.total_marks:g} marks total")
    if c1.button("✅ Approve rubric", type="primary", disabled=bool(problems)):
        rubric.approved = True
        ss.rubric, ss.rubric_rows, ss.rubric_notes, ss.rubric_title = rubric, edited.to_dict("records"), notes, title
        name = (title or "rubric").replace("/", "_").replace(" ", "_")
        save_rubric(rubric, RUBRIC_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{name}.json")
        st.success("Rubric approved and saved.")
    if ss.rubric:
        st.caption(f"Approved: {ss.rubric.title or 'untitled'} · {ss.rubric.total_marks:g} marks")

# ---------------- 2. submissions ----------------

with tab2:
    st.subheader("Submissions")
    st.markdown("Point at a folder: every PDF is one student; all images in one folder are one student's pages. "
                "Subfolders are searched too.")
    c1, c2 = st.columns([4, 1])
    if c2.button("Browse…", use_container_width=True):
        chosen = pick_folder()
        if chosen:
            ss.folder = chosen
    folder = c1.text_input("Submissions folder", value=ss.folder, placeholder="/Users/you/Desktop/Assignment 3")
    ups = st.file_uploader("…or upload files / a .zip", accept_multiple_files=True,
                           type=["pdf", "png", "jpg", "jpeg", "heic", "heif", "zip"], key="subs_upload")
    if st.button("Find submissions", type="primary"):
        try:
            if ups:
                folder = str(save_uploads(ups, WORK_DIR / "uploads" / f"{datetime.now():%Y%m%d-%H%M%S}_scripts"))
            ss.folder = folder
            ss.subs = find_submissions(folder)
            ss.selected = list(ss.subs)
            ss.subs_version = ss.get("subs_version", 0) + 1  # fresh table, so old edits do not carry over
        except (FileNotFoundError, OSError) as exc:
            st.error(str(exc))
    if ss.subs:
        root = Path(ss.folder)
        df = pd.DataFrame([{"grade": not looks_like_paper_or_key(s), "student_id": s.student_id, "files": len(s.files),
                            "first file": str(s.files[0].relative_to(root)) if root in s.files[0].parents else s.files[0].name}
                           for s in ss.subs])
        st.markdown(f"**Found {len(ss.subs)} files/folders to read.** Names and roll numbers written on the "
                    "paper are read automatically. If one PDF or folder holds several students (a scanned stack, "
                    "everyone's photos in one folder), it is split wherever a new name or roll number appears, "
                    "and each split is flagged so you can check it.")
        odd = [s.student_id for s in ss.subs if looks_like_paper_or_key(s)]
        if odd:
            st.warning("These look like a question paper, answer key or rubric, not a student's script: "
                       + ", ".join(odd) + ". They are unticked in the 'grade' column below; tick them if they "
                       "really are student work.")
        skipped = skipped_files(root) if root.is_dir() else []
        if skipped:
            with st.expander(f"{len(skipped)} file(s) skipped (not a PDF or image)"):
                st.write("\n".join(f"- {f.relative_to(root)}" for f in skipped))
        ed = st.data_editor(df, disabled=["files", "first file"], use_container_width=True, hide_index=True, key=f"subs_editor_{ss.get('subs_version', 0)}")
        for s, new_id in zip(ss.subs, ed["student_id"]):
            s.student_id = str(new_id).strip() or s.student_id
        ss.selected = [s for s, keep in zip(ss.subs, ed["grade"]) if keep]  # untick to leave a file out
        if len(ss.selected) < len(ss.subs):
            st.caption(f"{len(ss.subs) - len(ss.selected)} file(s)/folder(s) left out of grading.")
        sid = st.selectbox("Preview", [s.student_id for s in ss.subs])
        sub = next(s for s in ss.subs if s.student_id == sid)
        render_submission(sub, PAGES_CACHE)
        cols = st.columns(min(4, max(1, len(sub.pages))))
        for i, p in enumerate(sub.pages[:8]):
            cols[i % len(cols)].image(str(p), caption=f"page {i + 1}", use_container_width=True)

# ---------------- 3. grade ----------------

with tab3:
    st.subheader("Grade")
    chosen = ss.get("selected", ss.subs) if ss.subs else []
    ready = bool(ss.rubric) and bool(chosen) and bool(model)
    if not model:
        st.info("Install a local vision model first (see the sidebar).")
    if not ss.rubric:
        st.info("Approve a rubric in step 1 first.")
    if not ss.subs:
        st.info("Find submissions in step 2 first.")
    if ready:
        n_pages = sum(len(render_submission(s, PAGES_CACHE).pages) for s in chosen)
        st.markdown(f"**{len(chosen)} files/folders, {n_pages} pages** · rubric **{ss.rubric.title or 'untitled'}** "
                    f"({ss.rubric.total_marks:g} marks) · model **{model}**")
        # Measured on an M1 Pro (32 GB): 43-100 s per page across the three tested models (vlm_comparison).
        st.caption(f"Rough time on a laptop: {n_pages * 0.7:.0f}-{n_pages * 1.7:.0f} min. Finished pages are cached, "
                   "so you can stop and resume without losing work. Keep the computer awake and plugged in.")
        if st.button("▶ Start grading", type="primary"):
            bar = st.progress(0.0, text="Starting…")
            try:
                out = run_batch(ss.folder, ss.rubric, model=model, submissions=chosen,
                                use_second_opinion=second, consistency_check=consistency,
                                progress=lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m))
                ss.last_run = str(out["out_dir"])
                m = out["meta"]
                st.success(f"Done: {m['students']} students, {m['pages']} pages, {m['flags']} flags "
                           f"in {m['seconds'] / 60:.1f} min. Open step 4 to review and export.")
            except (ValueError, LLMError) as exc:
                st.error(str(exc))

# ---------------- 4. review & export ----------------

with tab4:
    st.subheader("Review & export")
    runs = list_runs()
    if not runs:
        st.info("No graded batches yet.")
    else:
        labels = [p.name for p in runs]
        default = labels.index(Path(ss.last_run).name) if ss.get("last_run") and Path(ss.last_run).name in labels else 0
        run = Run(runs[st.selectbox("Batch", range(len(runs)), index=default, format_func=lambda i: labels[i])])
        m = run.meta
        k1, k2, k3, k4 = st.columns(4)
        totals = [r.total for r in run.results]
        k1.metric("Students", len(run.results))
        k2.metric("Class average", f"{sum(totals) / len(totals):.1f} / {run.rubric.total_marks:g}" if totals else "—")
        k3.metric("Flags to check", len(run.flags))
        k4.markdown(f"<small>Model</small><br><b>{m['model']}</b>", unsafe_allow_html=True)

        marks = pd.DataFrame([{"student": r.student_id, "name": r.student_name, "roll": r.roll_number,
                               **{f"Q{g.question_id}": g.awarded for g in r.questions}, "total": r.total,
                               "flags": sum(f.student_id == r.student_id for f in run.flags)} for r in run.results])
        st.dataframe(marks, use_container_width=True, hide_index=True)
        if run.flags:
            with st.expander(f"⚠️ {len(run.flags)} flags"):
                st.dataframe(pd.DataFrame([f.model_dump() for f in run.flags]), use_container_width=True,
                             hide_index=True)

        st.divider()
        sid = st.selectbox("Student", [r.student_id for r in run.results])
        res = run.student(sid)
        st.markdown(f"### {res.student_name or sid} {('· ' + res.roll_number) if res.roll_number else ''} — "
                    f"**{res.total:g} / {run.rubric.total_marks:g}**")
        for fl in (f for f in run.flags if f.student_id == sid and not f.question_id):
            st.warning(fl.detail)
        pages_col, marks_col = st.columns([2, 3])
        with pages_col:
            pages = [Path(p) for p in res.page_images if Path(p).exists()]  # only this student's pages
            if not pages:
                pages = [pg for f in res.source_files if Path(f).exists()
                         for pg in render_file(Path(f), PAGES_CACHE / res.student_id)]
            for i, p in enumerate(pages):
                st.image(str(p), caption=f"page {i + 1}", use_container_width=True)
        with marks_col:
            for gq in res.questions:
                q = run.rubric.question(gq.question_id)
                qflags = [f for f in run.flags if f.student_id == sid and f.question_id == gq.question_id]
                head = f"Q{gq.question_id} — {gq.awarded:g}/{gq.max_marks:g}" + (" ⚠️" if qflags else "")
                with st.expander(head, expanded=bool(qflags)):
                    for fl in qflags:
                        st.warning(f"{fl.kind}: {fl.detail}")
                    st.caption("What the model read:")
                    st.code(gq.answer_text or "[no answer found]", language=None, wrap_lines=True)
                    if gq.second_opinion is not None:
                        st.caption(f"Trained-model second opinion: {gq.second_opinion:g}/{gq.max_marks:g}")
                    rows = [{"criterion": c.criterion_id,
                             "max": next((x.marks for x in q.criteria if x.id == c.criterion_id), 0),
                             "awarded": c.awarded} for c in gq.criteria]
                    for c, r_ in zip(gq.criteria, rows):
                        desc = next((x.description for x in q.criteria if x.id == c.criterion_id), "")
                        st.markdown(f"**{c.criterion_id} · {c.awarded:g}/{r_['max']:g}** — *{desc}*  \n{c.reason}"
                                    + (f"  \n> “{c.evidence}”" if c.evidence else ""))
                    if gq.comment:
                        st.caption(f"Feedback: {gq.comment}")
                    st.caption("Change marks here:")
                    rev_key = f"rev_{sid}_{gq.question_id}"  # bumped after a save so the boxes start empty again
                    rev = st.session_state.get(rev_key, 0)
                    ed = st.data_editor(pd.DataFrame(rows), key=f"ed_{sid}_{gq.question_id}_{rev}",
                                        disabled=["criterion", "max"], use_container_width=True, hide_index=True,
                                        column_config={"awarded": st.column_config.NumberColumn(min_value=0.0, step=0.25)})
                    why = st.text_input("Reason for any change", key=f"why_{sid}_{gq.question_id}_{rev}")
                    if st.button("Save changes", key=f"save_{sid}_{gq.question_id}"):
                        changed = [(r["criterion"], r["awarded"]) for r, o in zip(ed.to_dict("records"), rows)
                                   if abs(float(r["awarded"]) - float(o["awarded"])) > 1e-9]
                        if changed and not why.strip():
                            st.error("Give a reason for the change (it goes into the Excel file).")
                        else:
                            for cid, val in changed:
                                run.override(sid, gq.question_id, cid, val, why.strip())
                            run.save()
                            st.session_state[rev_key] = rev + 1  # fresh reason box, so an old reason is not reused
                            st.toast(f"Saved {len(changed)} change(s) to results and Excel.")
                            st.rerun()

        st.divider()
        xlsx = run.dir / "marks.xlsx"
        if xlsx.exists():
            st.download_button("⬇️ Download Excel (marks, deductions, answers, flags, rubric)", xlsx.read_bytes(),
                               file_name=f"marks_{run.dir.name}.xlsx", type="primary",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        fb = run.dir / "feedback.zip"
        if not fb.exists():  # batches graded before feedback PDFs existed
            write_feedback_zip(run.results, run.rubric, run.dir)
        st.download_button("⬇️ Download student feedback (one PDF per student, .zip)", fb.read_bytes(),
                           file_name=f"feedback_{run.dir.name}.zip", mime="application/zip")
        st.caption("Feedback PDFs show marks, the reason for every deduction and the quoted answer. They are "
                   "rebuilt after each mark change; review flags are not printed.")
        st.caption(f"Also saved in {run.dir} (marks.xlsx, feedback/)")
