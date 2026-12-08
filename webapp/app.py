"""Classify marking app (DECISIONS D9). Run:  streamlit run webapp/app.py

Steps: 1 Rubric -> 2 Submissions -> 3 Grade -> 4 Review & export.
Everything runs on this computer: page images go to a local Ollama model, never to the internet.
"""

from __future__ import annotations

import re
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from gradeai.marking.feedback import write_feedback_zip
from gradeai.marking.ingest import (IMAGE_EXT, PDF_EXT, find_submissions, looks_like_paper_or_key, render_file,
                                    render_submission, skipped_files)
from gradeai.marking.llm import DEFAULT_MODEL, LLMError, list_local_models
from gradeai.marking.review import Run, list_runs, remove_run
from gradeai.marking.rubric import (RUBRIC_COLUMNS, draft_rubric, load_rubric, rows_to_rubric, rubric_from_text,
                                    rubric_to_rows, save_rubric)
from gradeai.marking.run import WORK_DIR, run_batch

st.set_page_config(page_title="Classify", page_icon="📝", layout="wide")
ss = st.session_state
for key, value in {"rubric_rows": [], "rubric": None, "subs": None, "folder": "", "selected": []}.items():
    ss.setdefault(key, value)

PAGES_CACHE = WORK_DIR / "cache" / "pages"
RUBRIC_DIR = WORK_DIR / "rubrics"
VISION_HINTS = ("vl", "vision", "mistral-small3", "gemma3", "llava", "minicpm")
UPLOAD_TYPES = ["pdf", "png", "jpg", "jpeg", "heic", "heif"]

# Plain-English names for flags and rubric columns (the data keeps its short internal names).
FLAG_LABELS = {
    "llm_error": "Page not read: retry", "illegible": "Hard to read", "missing_answer": "No answer found",
    "low_confidence": "Model unsure", "model_disagreement": "Second opinion disagrees",
    "inconsistent": "Out of line with classmates", "near_duplicate": "Near-identical to another student",
    "unmapped_text": "Text not matched to a question", "identity": "Check who this is",
}
RUBRIC_LABELS = {
    "question": st.column_config.TextColumn("Q", width="small", help="Question label as printed, e.g. 1, 2a"),
    "question_text": st.column_config.TextColumn("Question", width="large"),
    "max_marks": st.column_config.NumberColumn("Q marks", min_value=0.0, step=0.5, width="small"),
    "criterion": st.column_config.TextColumn("Criterion", width="small"),
    "criterion_marks": st.column_config.NumberColumn("Marks", min_value=0.0, step=0.5, width="small"),
    "criterion_description": st.column_config.TextColumn("What earns these marks", width="large"),
    "model_answer": st.column_config.TextColumn("Model answer", width="large"),
}

st.markdown("""
<style>
  .block-container { padding-top: 2.2rem; max-width: 1280px; }
  [data-testid="stSidebar"] h1 { font-size: 1.55rem; }
  div[data-baseweb="tab-list"] button p { font-size: 1.02rem; font-weight: 600; }
  .gai-step { color: var(--text-color); opacity: .72; margin: -0.4rem 0 1rem 0; }
</style>""", unsafe_allow_html=True)


# ---------------- helpers ----------------

def flash(msg: str) -> None:
    """Show a message after the next rerun (st.rerun would otherwise wipe it)."""
    ss.flash = msg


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
                    if dest.resolve() in out.parents and not m.is_dir():  # refuse paths that escape the folder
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


def set_rubric(r, approved: bool = False) -> None:
    ss.rubric_rows, ss.rubric_notes, ss.rubric_title = rubric_to_rows(r), r.notes, r.title
    ss.rubric = r if (approved and r.approved) else None
    ss.rubric_version = ss.get("rubric_version", 0) + 1  # fresh editor so old edits do not carry over


def saved_rubric_label(path: Path | None) -> str:
    """'Quiz 3 · 12 marks · 8 Dec 2026' instead of the file name."""
    if path is None:
        return "Choose…"
    try:
        r = load_rubric(path)
    except Exception:  # a hand-edited or broken file should not break the page
        return f"{path.stem} (cannot be read)"
    stamp = path.stem.split("_", 1)[0]
    try:
        when = f"{datetime.strptime(stamp, '%Y%m%d-%H%M%S'):%-d %b}"
    except ValueError:
        when = f"{datetime.fromtimestamp(path.stat().st_mtime):%-d %b}"
    return f"{r.title or 'Untitled'} · {r.total_marks:g} marks · {when}"


def already_saved(rubric) -> bool:
    """Approving the same rubric twice should not fill the saved list with copies."""
    for path in RUBRIC_DIR.glob("*.json"):
        try:
            if load_rubric(path) == rubric:
                return True
        except Exception:
            continue
    return False


def intro(text: str) -> None:
    st.markdown(f"<p class='gai-step'>{text}</p>", unsafe_allow_html=True)


if "flash" in ss:
    st.toast(ss.pop("flash"))

# ---------------- sidebar ----------------

with st.sidebar:
    st.title("📝 Classify")
    st.caption("Marks handwritten scripts against your rubric. Runs entirely on this computer.")
    try:
        vision = [m for m in list_local_models() if any(h in m for h in VISION_HINTS)]
        # Instruct / non-thinking models first: thinking variants reason at length before every answer.
        vision.sort(key=lambda m: (0 if ("instruct" in m or "mistral" in m) else 1, m))
        if vision:
            default = vision.index(DEFAULT_MODEL) if DEFAULT_MODEL in vision else 0
            model = st.selectbox("Reading model", vision, index=default,
                                 help="Local models that can read images. Bigger models read better but are slower "
                                      "and need more memory.")
            if model == DEFAULT_MODEL:
                st.caption("Recommended: most accurate in our tests, needs about 8 GB of memory.")
            elif "30b" in model:
                st.caption("Strong reader, a little faster per page, needs about 20 GB of memory.")
            elif "mistral" in model:
                st.caption("⚠️ Least accurate in our tests and sometimes fails to read a page.")
            elif model.startswith("qwen3-vl") and "instruct" not in model:
                st.caption("⚠️ 'Thinking' version: very slow. Prefer an -instruct model.")
        else:
            model = None
            st.warning("No local reading model installed yet. In Terminal run:\n\n"
                       f"`ollama pull {DEFAULT_MODEL}`")
    except LLMError as exc:
        model = None
        st.error(str(exc))
    with st.expander("Checks", expanded=False):
        second = st.toggle("Trained-model second opinion", value=True,
                           help="The course's trained neural scorer re-scores every answer and flags big "
                                "disagreements for you to look at.")
        consistency = st.toggle("Cross-student consistency check", value=True,
                                help="After grading, compares marks for the same question across students and flags "
                                     "marks that look out of line.")
    st.divider()
    st.caption("🔒 Student work never leaves this computer. Results are saved in data/marking/.")

# Step status shown in the tab names, so the instructor can see what is done.
rubric_ok = ss.rubric is not None
subs_ok = bool(ss.selected)
runs = list_runs()
tabs = st.tabs([f"1 · Rubric {'✓' if rubric_ok else ''}", f"2 · Submissions {'✓' if subs_ok else ''}",
                f"3 · Grade {'✓' if runs else ''}", f"4 · Review & export {'✓' if runs else ''}"])
tab1, tab2, tab3, tab4 = tabs

# ---------------- 1. rubric ----------------

with tab1:
    st.subheader("Rubric")
    intro("Draft one from the question paper, paste your own marking scheme, or load a saved one. "
          "Check it, then approve it: grading only uses an approved rubric.")
    if ss.rubric:
        st.success(f"Approved: **{ss.rubric.title or 'untitled'}** · {len(ss.rubric.questions)} parts · "
                   f"{ss.rubric.total_marks:g} marks. You can still edit and approve again below.")
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.markdown("**Draft from the question paper**")
        paper = st.file_uploader("Question paper (PDF or photos)", type=UPLOAD_TYPES, accept_multiple_files=True,
                                 key="paper")
        key = st.file_uploader("Answer key / marking guide (optional)", type=UPLOAD_TYPES, accept_multiple_files=True,
                               key="key")
        instr = st.text_area("Instructions for the marker (optional)", height=80,
                             placeholder="e.g. Ignore spelling. Accept any valid algorithm. Method marks count.")
        if st.button("Draft rubric", type="primary", disabled=not paper or not model):
            with st.spinner(f"Reading the question paper with {model}… (about a minute per page)"):
                try:
                    r = draft_rubric(render_uploaded(paper, "paper"), render_uploaded(key, "key") if key else [],
                                     instructions=instr, model=model)
                    r.notes = (instr + " " + r.notes).strip()
                    set_rubric(r)
                    flash(f"Drafted {len(r.questions)} parts. Check them below, then approve.")
                    st.rerun()
                except LLMError as exc:
                    st.error(str(exc))
    with right:
        with st.container(border=True):
            st.markdown("**Use your own marking scheme**")
            scheme = st.text_area("Paste it as text", height=150,
                                  placeholder="Q1 (4 marks): LIFO vs FIFO, 2 marks; one use of each, 2 marks …")
            if st.button("Turn into a rubric", disabled=not scheme.strip() or not model):
                with st.spinner("Structuring your scheme…"):
                    try:
                        set_rubric(rubric_from_text(scheme, model=model))
                        flash("Scheme structured. Check it below, then approve.")
                        st.rerun()
                    except LLMError as exc:
                        st.error(str(exc))
        with st.container(border=True):
            saved = sorted(RUBRIC_DIR.glob("*.json"), reverse=True) if RUBRIC_DIR.exists() else []
            c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
            pick = c1.selectbox("Load a saved rubric", [None] + saved, format_func=saved_rubric_label)
            if c2.button("Load", disabled=pick is None, use_container_width=True):
                set_rubric(load_rubric(pick), approved=True)
                flash("Rubric loaded.")
                st.rerun()

    st.divider()
    if not ss.rubric_rows:
        st.info("No rubric yet. Draft one, paste a scheme or load a saved one above.")
        if st.button("…or type it in by hand"):
            ss.rubric_rows = [dict(question="1", question_text="", max_marks=0.0, criterion="C1",
                                   criterion_marks=0.0, criterion_description="", model_answer="")]
            st.rerun()
    else:
        st.markdown("**Check and edit.** One row per criterion; each question's criteria must add up to its marks. "
                    "Add or delete rows at the bottom of the table.")
        edited = st.data_editor(pd.DataFrame(ss.rubric_rows, columns=RUBRIC_COLUMNS), num_rows="dynamic",
                                use_container_width=True, hide_index=True, column_config=RUBRIC_LABELS,
                                key=f"rubric_editor_{ss.get('rubric_version', 0)}")
        c1, c2 = st.columns(2)
        title = c1.text_input("Assignment name", value=ss.get("rubric_title", ""), placeholder="e.g. Quiz 3, Data Structures")
        notes = c2.text_input("General marking notes", value=ss.get("rubric_notes", ""),
                              placeholder="e.g. Ignore spelling mistakes")
        rubric, problems = rows_to_rubric(edited.to_dict("records"), title=title, notes=notes)
        c1, c2 = st.columns([1, 3], vertical_alignment="center")
        if problems:
            c2.warning("Fix before approving:\n\n" + "\n".join(f"- {p}" for p in problems))
        else:
            c2.caption(f"{len(rubric.questions)} parts · {rubric.total_marks:g} marks total")
        if c1.button("✅ Approve rubric", type="primary", disabled=bool(problems), use_container_width=True):
            rubric.approved = True
            ss.rubric, ss.rubric_rows, ss.rubric_notes, ss.rubric_title = rubric, edited.to_dict("records"), notes, title
            if not already_saved(rubric):
                name = re.sub(r"[^A-Za-z0-9_-]+", "_", title or "rubric").strip("_") or "rubric"
                save_rubric(rubric, RUBRIC_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{name}.json")
            flash("Rubric approved and saved. Next: 2 · Submissions.")
            st.rerun()

# ---------------- 2. submissions ----------------

with tab2:
    st.subheader("Submissions")
    intro("Choose the folder with the scripts: PDFs and photos (including iPhone .HEIC), in any subfolders. "
          "Each PDF is a student, and photos in one folder are one student's pages. If one file holds several "
          "students, it is split wherever a new name or roll number appears.")
    c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
    if c2.button("Browse…", use_container_width=True):
        chosen = pick_folder()
        if chosen:
            ss.folder = chosen
    folder = c1.text_input("Scripts folder", value=ss.folder, placeholder="/Users/you/Desktop/Quiz 3 scripts")
    with st.expander("…or upload files / a .zip instead"):
        ups = st.file_uploader("Upload", type=UPLOAD_TYPES + ["zip"], accept_multiple_files=True,
                               key="subs_upload", label_visibility="collapsed")
    if st.button("Find submissions", type="primary", disabled=not (folder.strip() or ups)):
        try:
            if ups:
                folder = str(save_uploads(ups, WORK_DIR / "uploads" / f"{datetime.now():%Y%m%d-%H%M%S}_scripts"))
            ss.folder = folder
            ss.subs = find_submissions(folder)
            ss.selected = [s for s in ss.subs if not looks_like_paper_or_key(s)]
            ss.subs_version = ss.get("subs_version", 0) + 1  # fresh table, so old edits do not carry over
            st.rerun()
        except (FileNotFoundError, OSError) as exc:
            st.error(str(exc))
    if ss.subs:
        root = Path(ss.folder)
        odd = [s.student_id for s in ss.subs if looks_like_paper_or_key(s)]
        if odd:
            st.warning("These look like a question paper, answer key or rubric, not a student's script, so they "
                       f"are left out: **{', '.join(odd)}**. Tick them under Include if they are student work.")
        skipped = skipped_files(root) if root.is_dir() else []
        df = pd.DataFrame([{"include": not looks_like_paper_or_key(s), "student_id": s.student_id, "files": len(s.files),
                            "first file": str(s.files[0].relative_to(root)) if root in s.files[0].parents else s.files[0].name}
                           for s in ss.subs])
        st.markdown(f"**{len(ss.subs)} files/folders found**" + (f" · {len(skipped)} other files ignored" if skipped else ""))
        ed = st.data_editor(df, disabled=["files", "first file"], use_container_width=True, hide_index=True,
                            key=f"subs_editor_{ss.get('subs_version', 0)}",
                            column_config={"include": st.column_config.CheckboxColumn("Include", width="small"),
                                           "student_id": st.column_config.TextColumn("Student / file (editable)"),
                                           "files": st.column_config.NumberColumn("Files", width="small"),
                                           "first file": st.column_config.TextColumn("First file")})
        for s, new_id in zip(ss.subs, ed["student_id"]):
            s.student_id = str(new_id).strip() or s.student_id
        ss.selected = [s for s, keep in zip(ss.subs, ed["include"]) if keep]
        if skipped:
            with st.expander(f"{len(skipped)} file(s) ignored (not a PDF or image)"):
                st.write("\n".join(f"- {f.relative_to(root)}" for f in skipped))
        sid = st.selectbox("Preview pages", [s.student_id for s in ss.subs])
        sub = next(s for s in ss.subs if s.student_id == sid)
        render_submission(sub, PAGES_CACHE)
        cols = st.columns(4)
        for i, p in enumerate(sub.pages[:8]):
            cols[i % 4].image(str(p), caption=f"page {i + 1}", use_container_width=True)
        if len(sub.pages) > 8:
            st.caption(f"…and {len(sub.pages) - 8} more pages.")

# ---------------- 3. grade ----------------

with tab3:
    st.subheader("Grade")
    chosen = ss.selected if ss.subs else []
    missing = [msg for ok, msg in ((model, "install a reading model (see the sidebar)"),
                                   (ss.rubric, "approve a rubric in step 1"),
                                   (chosen, "choose submissions in step 2")) if not ok]
    if missing:
        st.info("Before grading: " + "; ".join(missing) + ".")
    else:
        n_pages = sum(len(render_submission(s, PAGES_CACHE).pages) for s in chosen)
        intro("Each page is read, then every answer is marked against each rubric criterion with a reason and a "
              "quote from the student's work. Finished pages are saved as they go, so you can stop and resume.")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Files / folders", len(chosen))
        k2.metric("Pages", n_pages)
        k3.metric("Marks", f"{ss.rubric.total_marks:g}", help=ss.rubric.title or None)
        # Measured on an M1 Pro (32 GB): 36-100 s per page across the tested models (vlm_comparison).
        k4.metric("Rough time", f"{n_pages * 0.7:.0f}–{n_pages * 1.7:.0f} min")
        st.caption(f"Rubric: {ss.rubric.title or 'untitled'} · Model: {model} · Keep the computer awake and plugged in.")
        if st.button("▶ Start grading", type="primary"):
            bar = st.progress(0.0, text="Starting…")
            try:
                out = run_batch(ss.folder, ss.rubric, model=model, submissions=chosen,
                                use_second_opinion=second, consistency_check=consistency,
                                progress=lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m))
                ss.last_run = str(out["out_dir"])
                m = out["meta"]
                flash(f"Done: {m['students']} students, {m['pages']} pages in {m['seconds'] / 60:.1f} min. "
                      "Open 4 · Review & export.")
                st.rerun()
            except (ValueError, LLMError) as exc:
                st.error(str(exc))

# ---------------- 4. review & export ----------------

with tab4:
    st.subheader("Review & export")
    if not runs:
        st.info("No graded batches yet. Grade one in step 3.")
    else:
        names = [p.name for p in runs]
        default = names.index(Path(ss.last_run).name) if ss.get("last_run") and Path(ss.last_run).name in names else 0
        loaded = {p: Run(p) for p in runs}
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        pick = c1.selectbox("Batch", runs, index=default, format_func=lambda p: loaded[p].label)
        run = loaded[pick]
        with c2.popover("Remove…", use_container_width=True):
            st.write("Move this batch to data/marking/trash? You can move it back from there.")
            if st.button("Move to trash", type="primary"):
                remove_run(run.dir)
                ss.pop("last_run", None)
                flash("Batch moved to trash.")
                st.rerun()

        totals = [r.total for r in run.results if r.complete]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Students", len(run.results))
        k2.metric("Class average", f"{sum(totals) / len(totals):.1f} / {run.rubric.total_marks:g}" if totals else "—",
                  help="Fully graded students only." if len(totals) < len(run.results) else None)
        k3.metric("Flags to check", len(run.flags))
        k4.metric("Changed by you", len(run.overrides))

        incomplete = run.incomplete()
        if incomplete:
            st.error(f"**{len(incomplete)} student(s) not fully graded:** the model could not read some pages "
                     f"({', '.join(r.student_name or r.student_id for r in incomplete)}). Their marks are incomplete, "
                     "they are left out of the class average, and they get no "
                     "feedback PDF until this is fixed.")
            if st.button("🔁 Retry unread pages", type="primary"):
                with st.spinner("Re-reading the failed pages…"):
                    try:
                        n = run.retry_incomplete(model=model or None, use_second_opinion=second)
                        flash(f"{n} of {len(incomplete)} student(s) are now fully graded.")
                        st.rerun()
                    except LLMError as exc:
                        st.error(str(exc))

        d1, d2 = st.columns(2)
        xlsx = run.dir / "marks.xlsx"
        if xlsx.exists():
            d1.download_button("⬇️ Excel: marks, deductions, answers, flags, rubric", xlsx.read_bytes(),
                               file_name=f"marks_{run.dir.name}.xlsx", type="primary", use_container_width=True,
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        fb = run.dir / "feedback.zip"
        if not fb.exists():  # batches graded before feedback PDFs existed
            write_feedback_zip(run.results, run.rubric, run.dir)
        d2.download_button("⬇️ Student feedback: one PDF each (.zip)", fb.read_bytes(),
                           file_name=f"feedback_{run.dir.name}.zip", mime="application/zip", use_container_width=True)
        st.caption(f"Both files update after every change you make. Saved in {run.dir}")

        flag_count = {}
        for f in run.flags:
            flag_count[f.student_id] = flag_count.get(f.student_id, 0) + 1
        marks = pd.DataFrame([{"File / folder": r.student_id, "Name": r.student_name, "Roll no.": r.roll_number,
                               **{f"Q{g.question_id}": g.awarded for g in r.questions}, "Total": r.total,
                               "Flags": flag_count.get(r.student_id, 0),
                               "Status": "✓" if r.complete else "⚠️ Incomplete"} for r in run.results])
        st.dataframe(marks, use_container_width=True, hide_index=True,
                     column_config={"Status": st.column_config.TextColumn(width="medium")})
        if run.flags:
            with st.expander(f"⚠️ All {len(run.flags)} flags"):
                names = {r.student_id: r.student_name or r.student_id for r in run.results}
                st.dataframe(pd.DataFrame([{"Student": names.get(f.student_id, f.student_id), "Q": f.question_id,
                                            "Issue": FLAG_LABELS.get(f.kind, f.kind), "Details": f.detail}
                                           for f in run.flags]),
                             use_container_width=True, hide_index=True,
                             column_config={"Details": st.column_config.TextColumn(width="large")})

        st.divider()
        order = sorted(run.results, key=lambda r: (r.complete, -flag_count.get(r.student_id, 0)))  # problems first
        def student_label(s: str) -> str:
            r = run.student(s)
            who = " · ".join(x for x in (r.student_name, r.roll_number) if x) or s
            extra = [] if r.complete else ["incomplete"]
            if flag_count.get(s):
                extra.append(f"{flag_count[s]} flag(s)")
            return who + (f"  ({', '.join(extra)})" if extra else "")

        sid = st.selectbox("Student (problems first)", [r.student_id for r in order], format_func=student_label)
        res = run.student(sid)
        who = " · ".join(x for x in (res.student_name, res.roll_number) if x) or sid
        st.markdown(f"### {who} — {res.total:g} / {run.rubric.total_marks:g}"
                    + ("" if res.complete else "  ⚠️ incomplete"))
        for fl in (f for f in run.flags if f.student_id == sid and not f.question_id):
            st.warning(f"**{FLAG_LABELS.get(fl.kind, fl.kind)}:** {fl.detail}")
        pages_col, marks_col = st.columns([2, 3], gap="large")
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
                head = f"Q{gq.question_id} — {gq.awarded:g} / {gq.max_marks:g}" + ("   ⚠️" if qflags else "")
                with st.expander(head, expanded=bool(qflags)):
                    for fl in qflags:
                        st.warning(f"**{FLAG_LABELS.get(fl.kind, fl.kind)}:** {fl.detail}")
                    st.caption("What the model read")
                    st.code(gq.answer_text or "[no answer found]", language=None, wrap_lines=True)
                    if gq.second_opinion is not None:
                        st.caption(f"Trained-model second opinion: {gq.second_opinion:g} / {gq.max_marks:g}")
                    rows = [{"criterion": c.criterion_id,
                             "max": next((x.marks for x in q.criteria if x.id == c.criterion_id), 0),
                             "awarded": c.awarded} for c in gq.criteria]
                    for c, r_ in zip(gq.criteria, rows):
                        desc = next((x.description for x in q.criteria if x.id == c.criterion_id), "")
                        st.markdown(f"**{c.criterion_id} · {c.awarded:g} / {r_['max']:g}** — *{desc}*  \n{c.reason}"
                                    + (f"  \n> “{c.evidence}”" if c.evidence else ""))
                    if gq.comment:
                        st.caption(f"Feedback: {gq.comment}")
                    rev_key = f"rev_{sid}_{gq.question_id}"  # bumped after a save so the boxes start empty again
                    rev = ss.get(rev_key, 0)
                    with st.container(border=True):
                        st.caption("Change a mark: edit 'Awarded', give a reason, save.")
                        ed = st.data_editor(pd.DataFrame(rows), key=f"ed_{sid}_{gq.question_id}_{rev}",
                                            disabled=["criterion", "max"], use_container_width=True, hide_index=True,
                                            column_config={"criterion": "Criterion", "max": "Out of",
                                                           "awarded": st.column_config.NumberColumn(
                                                               "Awarded", min_value=0.0, step=0.25)})
                        why = st.text_input("Reason (goes into the Excel file and the student's feedback)",
                                            key=f"why_{sid}_{gq.question_id}_{rev}")
                        if st.button("Save changes", key=f"save_{sid}_{gq.question_id}"):
                            changed = [(r["criterion"], r["awarded"]) for r, o in zip(ed.to_dict("records"), rows)
                                       if abs(float(r["awarded"]) - float(o["awarded"])) > 1e-9]
                            if not changed:
                                st.info("No marks were changed.")
                            elif not why.strip():
                                st.error("Give a reason for the change.")
                            else:
                                for cid, val in changed:
                                    run.override(sid, gq.question_id, cid, val, why.strip())
                                run.save()
                                ss[rev_key] = rev + 1  # fresh reason box, so an old reason is not reused
                                flash("Saved. Excel and feedback updated.")
                                st.rerun()
