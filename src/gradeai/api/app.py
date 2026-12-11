"""Local web server for the Classify marking app (DECISIONS D10).

It is a thin layer: every endpoint calls the marking engine in gradeai.marking and returns JSON. The React
front end (frontend/, built into ./static) is served from the same address, so the instructor opens one
page. Start it with  python scripts/serve.py  and it listens on 127.0.0.1 only.

Safety rules kept here, because the server can read the instructor's files:
  * only host names localhost / 127.0.0.1 are answered (blocks "DNS rebinding" from a web page);
  * every request that changes something must carry the X-Classify header, which a browser will not add
    to a request coming from another site, so a page open in another tab cannot trigger actions;
  * images and downloads are served only from inside the app's data folder.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pymupdf
from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from gradeai.api.jobs import Job, JobBusy, JobManager
from gradeai.marking import run as run_module
from gradeai.marking.feedback import write_student_pdf
from gradeai.marking.ingest import (IMAGE_EXT, PDF_EXT, find_submissions, looks_like_paper_or_key, pdf_page_texts,
                                    render_file, render_submission, save_upload, skipped_files)
from gradeai.marking.llm import DEFAULT_MODEL, LLMError, list_local_models, model_note, vision_models
from gradeai.marking.review import Run, list_runs, remove_run
from gradeai.marking.risk import student_risk
from gradeai.marking.rubric import draft_rubric, load_rubric, rubric_from_text, rubric_problems, save_rubric
from gradeai.marking.schemas import Rubric

STATIC_DIR = Path(__file__).parent / "static"
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]", "testserver"]  # testserver: FastAPI's test client
FLAG_LABELS = {
    "llm_error": "Page not read", "illegible": "Hard to read", "missing_answer": "No answer found",
    "low_confidence": "Model unsure", "model_disagreement": "Second opinion disagrees",
    "inconsistent": "Out of line with classmates", "near_duplicate": "Near-identical to another student",
    "unmapped_text": "Text not matched to a question", "identity": "Check who this is",
}


# ---------- request bodies ----------

class FolderIn(BaseModel):
    folder: str


class RubricIn(BaseModel):
    rubric: Rubric


class TextRubricIn(BaseModel):
    scheme: str
    model: str = DEFAULT_MODEL


class GradeIn(BaseModel):
    rubric: Rubric
    folder: str
    student_ids: list[str] = Field(description="Submissions to grade (ids from /scan)")
    model: str = DEFAULT_MODEL
    second_opinion: bool = True
    consistency: bool = True


class MarkIn(BaseModel):
    student_id: str
    question_id: str
    criterion_id: str
    marks: float
    reason: str
    reviewer: str = "Instructor"


class IdentityIn(BaseModel):
    student_name: str = ""
    roll_number: str = ""
    reviewer: str = "Instructor"


class ReviewedIn(BaseModel):
    done: bool


class RetryIn(BaseModel):
    model: str | None = None


def create_app(work_dir: Path | None = None) -> FastAPI:
    """Build the app. Tests pass a temporary work_dir so they never touch real batches."""
    work = Path(work_dir) if work_dir else run_module.WORK_DIR
    runs_dir, rubric_dir, pages_dir = work / "runs", work / "rubrics", work / "cache" / "pages"
    jobs = JobManager(work / "jobs")
    run_locks: dict[str, threading.Lock] = {}
    locks_guard = threading.Lock()

    def run_lock(run_id: str) -> threading.Lock:
        """One lock per batch: two edits (or an edit during a retry) must not overwrite each other."""
        with locks_guard:
            return run_locks.setdefault(run_id, threading.Lock())

    @contextmanager
    def editing(run_id: str):
        """Hold the batch's lock for a quick edit; answer 'busy' instead of hanging while a retry runs."""
        lock = run_lock(run_id)
        if not lock.acquire(timeout=10):
            raise HTTPException(409, "This batch is being updated (retrying unread pages). Try again when it finishes.")
        try:
            yield
        finally:
            lock.release()

    app = FastAPI(title="Classify", docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)

    @app.middleware("http")
    async def require_app_header(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-classify") != "1":
            return JSONResponse({"detail": "Missing X-Classify header."}, status_code=403)
        return await call_next(request)

    api = APIRouter(prefix="/api")

    # ---------- helpers ----------

    def rel(path: str | Path) -> str:
        """URL for a file inside the work folder (absolute paths never go to the browser)."""
        try:
            return "/api/files/" + Path(path).resolve().relative_to(work.resolve()).as_posix()
        except ValueError:
            return ""

    def open_run(run_id: str) -> Run:
        path = (runs_dir / run_id).resolve()
        if runs_dir.resolve() not in path.parents or not (path / "results.json").exists():
            raise HTTPException(404, "Batch not found.")
        return Run(path)

    def student_or_404(run: Run, sid: str):
        try:
            return run.student(sid)
        except StopIteration:
            raise HTTPException(404, f"No student {sid!r} in this batch.") from None

    def run_summary(run: Run) -> dict:
        complete = [r for r in run.results if r.complete]
        return {
            "id": run.id, "label": run.label, "title": run.rubric.title or "Untitled", "created": run.meta.get("created"),
            "model": run.meta.get("model"), "student_count": len(run.results), "total_marks": run.rubric.total_marks,
            "average": round(sum(r.total for r in complete) / len(complete), 2) if complete else None,
            "flag_count": len(run.flags), "incomplete": len(run.results) - len(complete),
            "reviewed_count": len([s for s in run.reviewed if any(r.student_id == s for r in run.results)]),
            "changes": len(run.overrides), "seconds": run.meta.get("seconds"), "pages": run.meta.get("pages"),
        }

    def run_detail(run: Run) -> dict:
        students = []
        for r in run.results:
            d = r.model_dump()
            d["total"], d["complete"] = r.total, r.complete
            d["page_urls"] = [rel(p) for p in r.page_images]
            risk, d["risk_score"] = student_risk(r, run.flags)
            for q in d["questions"]:
                q["risk"] = risk.get(q["question_id"], "none")
            d["source_files"] = [Path(f).name for f in r.source_files]
            d.pop("page_images")
            students.append(d)
        return {**run_summary(run), "meta": run.meta, "rubric": run.rubric.model_dump(), "students": students,
                "flags": [{**f.model_dump(), "label": FLAG_LABELS.get(f.kind, f.kind)} for f in run.flags],
                "overrides": run.overrides, "reviewed": run.reviewed, "remark_candidates": run.remark_candidates()}

    def rubric_entry(path: Path) -> dict | None:
        try:
            r = load_rubric(path)
        except Exception:
            return None
        stamp = path.stem.split("_", 1)[0]
        try:
            saved = datetime.strptime(stamp, "%Y%m%d-%H%M%S").isoformat()
        except ValueError:
            saved = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
        return {"id": path.name, "title": r.title or "Untitled", "total_marks": r.total_marks,
                "parts": len(r.questions), "saved": saved}

    def page_count(path: Path) -> int:
        if path.suffix.lower() in PDF_EXT:
            try:
                with pymupdf.open(path) as doc:
                    return doc.page_count
            except Exception:
                return 0
        return 1

    def start_job(*args, **kwargs) -> Job:
        try:
            return jobs.start(*args, **kwargs)
        except JobBusy as exc:
            raise HTTPException(409, str(exc)) from None

    # ---------- status ----------

    @api.get("/status")
    def status():
        try:
            installed = list_local_models()
            ollama, error = True, ""
        except LLMError as exc:
            installed, ollama, error = [], False, str(exc)
        models = [{"name": m, "level": model_note(m)[0], "note": model_note(m)[1]} for m in vision_models(installed)]
        from gradeai.marking.second_opinion import default_run
        active = jobs.active()
        return {"ollama": ollama, "ollama_error": error, "models": models, "default_model": DEFAULT_MODEL,
                "second_opinion_available": default_run() is not None, "work_dir": str(work),
                "job": active.public() if active else None, "platform": sys.platform}

    # ---------- rubrics ----------

    @api.get("/rubrics")
    def rubrics():
        found = [rubric_entry(p) for p in sorted(rubric_dir.glob("*.json"), reverse=True)] if rubric_dir.exists() else []
        return [r for r in found if r]

    @api.get("/rubrics/{rubric_id}")
    def get_rubric(rubric_id: str):
        path = rubric_dir / Path(rubric_id).name
        if not path.exists():
            raise HTTPException(404, "Rubric not found.")
        return load_rubric(path).model_dump()

    @api.delete("/rubrics/{rubric_id}")
    def delete_rubric(rubric_id: str):
        path = rubric_dir / Path(rubric_id).name
        if not path.exists():
            raise HTTPException(404, "Rubric not found.")
        trash = work / "trash" / "rubrics"
        trash.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(trash / path.name))
        return {"ok": True}

    @api.post("/rubrics/check")
    def check_rubric(body: RubricIn):
        return {"problems": rubric_problems(body.rubric), "total_marks": body.rubric.total_marks}

    @api.post("/rubrics")
    def approve_rubric(body: RubricIn):
        """Approve and save. The same rubric approved twice is saved once."""
        problems = rubric_problems(body.rubric)
        if problems:
            raise HTTPException(422, {"problems": problems})
        rubric = body.rubric.model_copy(update={"approved": True})
        for path in rubric_dir.glob("*.json") if rubric_dir.exists() else []:
            try:
                if load_rubric(path) == rubric:
                    return {"id": path.name, "rubric": rubric.model_dump()}
            except Exception:
                continue
        name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (rubric.title or "rubric")).strip("_")
        path = rubric_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{name or 'rubric'}.json"
        save_rubric(rubric, path)
        return {"id": path.name, "rubric": rubric.model_dump()}

    @api.post("/rubrics/draft")
    def draft(paper: list[UploadFile] = File(...), key: list[UploadFile] = File(default=[]),
              instructions: str = Form(""), model: str = Form(DEFAULT_MODEL)):
        """Read the question paper (and optional answer key) with the local model and propose a rubric."""
        folder = work / "uploads" / f"{datetime.now():%Y%m%d-%H%M%S}_rubric"

        texts: dict[str, list[str]] = {"paper": [], "key": []}

        def pages(files: list[UploadFile], sub: str) -> list[Path]:
            saved = [p for f in files for p in save_upload(f.filename or "file", f.file.read(), folder / sub)]
            usable = [p for p in saved if p.suffix.lower() in PDF_EXT | IMAGE_EXT]
            out = []
            for p in usable:
                rendered = render_file(p, pages_dir / f"_{sub}")
                out += rendered
                texts[sub] += pdf_page_texts(p, len(rendered))  # a typed paper's own text, to check the draft
            return out

        paper_pages, key_pages = pages(paper, "paper"), pages(key, "key")
        if not paper_pages:
            raise HTTPException(422, "Upload the question paper as a PDF or photos.")
        try:
            run_module.check_model(model)
            rubric = draft_rubric(paper_pages, key_pages, instructions, model=model, page_texts=texts["paper"])
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from None
        return {"rubric": rubric.model_dump(), "problems": rubric_problems(rubric)}

    @api.post("/rubrics/from-text")
    def from_text(body: TextRubricIn):
        if not body.scheme.strip():
            raise HTTPException(422, "Paste the marking scheme first.")
        try:
            run_module.check_model(body.model)
            rubric = rubric_from_text(body.scheme, model=body.model)
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from None
        return {"rubric": rubric.model_dump(), "problems": rubric_problems(rubric)}

    # ---------- submissions ----------

    @api.post("/scan")
    def scan(body: FolderIn):
        root = Path(body.folder).expanduser()
        try:
            subs = find_submissions(root)
        except FileNotFoundError:
            raise HTTPException(404, f"Folder not found: {body.folder}") from None
        root = root.resolve()
        out = []
        for s in subs:
            files = [f.relative_to(root).as_posix() for f in s.files]
            out.append({"id": s.student_id, "files": files, "n_files": len(files),
                        "pages": sum(page_count(f) for f in s.files),
                        "likely_not_script": looks_like_paper_or_key(s)})
        return {"folder": str(root), "submissions": out,
                "skipped": [p.relative_to(root).as_posix() for p in skipped_files(root)]}

    @api.post("/scan/preview")
    def preview(body: FolderIn, student_id: str):
        subs = {s.student_id: s for s in find_submissions(Path(body.folder).expanduser())}
        if student_id not in subs:
            raise HTTPException(404, "Submission not found.")
        sub = render_submission(subs[student_id], pages_dir)
        return {"pages": [rel(p) for p in sub.pages]}

    @api.post("/uploads")
    def upload(files: list[UploadFile] = File(...)):
        folder = work / "uploads" / f"{datetime.now():%Y%m%d-%H%M%S}_scripts"
        for f in files:
            save_upload(f.filename or "file", f.file.read(), folder)
        return {"folder": str(folder)}

    @api.post("/pick-folder")
    def pick_folder():
        """Open the computer's own folder picker (the server runs on the instructor's computer)."""
        if sys.platform != "darwin":
            raise HTTPException(501, "Type or paste the folder path instead.")
        r = subprocess.run(["osascript", "-e", 'POSIX path of (choose folder with prompt "Choose the scripts folder")'],
                           capture_output=True, text=True, timeout=600)
        return {"folder": r.stdout.strip()}  # empty if the instructor pressed Cancel

    # ---------- jobs ----------

    def grade_task(job: Job, report) -> str:
        p = job.params
        rubric = Rubric.model_validate(p["rubric"])
        wanted = set(p["student_ids"])
        subs = [s for s in find_submissions(p["folder"]) if s.student_id in wanted]
        if not subs:
            raise ValueError("None of the chosen submissions are in the folder any more.")
        out = run_module.run_batch(p["folder"], rubric, model=p["model"], out_dir=runs_dir / p["run_id"],
                                   submissions=subs, use_second_opinion=p["second_opinion"],
                                   consistency_check=p["consistency"], progress=report)
        return Path(out["out_dir"]).name

    def retry_task(job: Job, report) -> str:
        run_id = job.params["run_id"]
        with run_lock(run_id):
            run = open_run(run_id)
            fixed = run.retry_incomplete(model=job.params.get("model"), progress=lambda m: report(None, m))
        report(1.0, f"{fixed} student(s) now complete.")
        return run_id

    def remark_task(job: Job, report) -> str:
        run_id = job.params["run_id"]
        with run_lock(run_id):
            run = open_run(run_id)
            changed = run.remark_with_corrections(model=job.params.get("model"), progress=lambda m: report(None, m))
        report(1.0, f"{changed} part(s) changed after marking again with your corrections.")
        return run_id

    @api.post("/jobs/grade")
    def grade(body: GradeIn):
        problems = rubric_problems(body.rubric)
        if problems:
            raise HTTPException(422, {"problems": problems})
        if not body.student_ids:
            raise HTTPException(422, "Choose at least one submission.")
        if not Path(body.folder).expanduser().is_dir():
            raise HTTPException(404, f"Folder not found: {body.folder}")
        try:
            run_module.check_model(body.model)  # fail now, not two minutes into the job
        except LLMError as exc:
            raise HTTPException(502, str(exc)) from None
        rubric = body.rubric.model_copy(update={"approved": True})
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{body.model.replace(':', '_').replace('/', '_')}"
        params = {**body.model_dump(), "rubric": rubric.model_dump(), "run_id": run_id}
        title = f"Grading {len(body.student_ids)} submission(s) · {rubric.title or 'Untitled'}"
        return start_job("grade", title, params, grade_task, run_id=run_id).public()

    @api.get("/jobs")
    def list_jobs():
        return [j.public() for j in jobs.recent()]

    @api.get("/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found.")
        return job.public()

    @api.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        if not jobs.cancel(job_id):
            raise HTTPException(409, "This job is not running.")
        return jobs.get(job_id).public()

    @api.post("/jobs/{job_id}/resume")
    def resume_job(job_id: str):
        old = jobs.get(job_id)
        if old is None:
            raise HTTPException(404, "Job not found.")
        if old.status not in ("interrupted", "cancelled", "failed"):
            raise HTTPException(409, "Only a stopped or failed job can be resumed.")
        task = {"grade": grade_task, "retry": retry_task, "remark": remark_task}[old.kind]
        new = start_job(old.kind, old.title, old.params, task, run_id=old.run_id)
        jobs.mark_resumed(old, new)
        return new.public()

    # ---------- batches ----------

    @api.get("/runs")
    def runs():
        out = []
        for path in list_runs(runs_dir):
            try:
                out.append(run_summary(Run(path)))
            except Exception:  # one damaged batch must not hide the others
                out.append({"id": path.name, "label": path.name, "broken": True})
        return out

    @api.get("/runs/{run_id}")
    def get_run(run_id: str):
        return run_detail(open_run(run_id))

    @api.delete("/runs/{run_id}")
    def delete_run(run_id: str):
        with editing(run_id):
            moved = remove_run(open_run(run_id).dir)
        return {"ok": True, "moved_to": str(moved)}

    @api.post("/runs/{run_id}/marks")
    def change_mark(run_id: str, body: MarkIn):
        if not body.reason.strip():
            raise HTTPException(422, "Give a reason for the change; it is kept in the log and shown to the student.")
        with editing(run_id):
            run = open_run(run_id)
            student_or_404(run, body.student_id)
            q = run.rubric.question(body.question_id)
            if q is None or not any(c.id == body.criterion_id for c in q.criteria):
                raise HTTPException(404, "No such question or criterion in this rubric.")
            run.override(body.student_id, body.question_id, body.criterion_id, body.marks, body.reason.strip(),
                         reviewer=body.reviewer.strip() or "Instructor")
            run.save()
        return run_detail(run)

    @api.post("/runs/{run_id}/students/{sid}/identity")
    def change_identity(run_id: str, sid: str, body: IdentityIn):
        with editing(run_id):
            run = open_run(run_id)
            student_or_404(run, sid)
            run.set_identity(sid, body.student_name, body.roll_number, reviewer=body.reviewer.strip() or "Instructor")
            run.save()
        return run_detail(run)

    @api.post("/runs/{run_id}/students/{sid}/reviewed")
    def set_reviewed(run_id: str, sid: str, body: ReviewedIn):
        with editing(run_id):
            run = open_run(run_id)
            student_or_404(run, sid)
            run.set_reviewed(sid, body.done)
            run.save_record()
        return {"reviewed": run.reviewed}

    @api.post("/runs/{run_id}/retry")
    def retry(run_id: str, body: RetryIn):
        run = open_run(run_id)
        if not run.incomplete():
            raise HTTPException(409, "Every student in this batch is complete.")
        params = {"run_id": run_id, "model": body.model or run.meta.get("model")}
        return start_job("retry", f"Retrying unread pages · {run.rubric.title or run_id}", params, retry_task,
                         run_id=run_id).public()

    @api.post("/runs/{run_id}/remark")
    def remark(run_id: str, body: RetryIn):
        run = open_run(run_id)
        if run.incomplete():
            raise HTTPException(409, "Some students are not fully read yet. Retry their pages first.")
        if not run.remark_candidates():
            raise HTTPException(409, "Nothing to re-mark: change a mark (with a reason) on a question first, and "
                                     "leave the students you want re-marked unreviewed.")
        params = {"run_id": run_id, "model": body.model or run.meta.get("model")}
        return start_job("remark", f"Re-marking with your corrections · {run.rubric.title or run_id}", params,
                         remark_task, run_id=run_id).public()

    @api.get("/runs/{run_id}/download/marks.xlsx")
    def download_xlsx(run_id: str):
        run = open_run(run_id)
        name = f"{(run.rubric.title or 'marks').replace('/', '_')} marks.xlsx"
        return FileResponse(run.dir / "marks.xlsx", filename=name)

    @api.get("/runs/{run_id}/download/feedback.zip")
    def download_zip(run_id: str):
        run = open_run(run_id)
        return FileResponse(run.dir / "feedback.zip", filename=f"{(run.rubric.title or 'feedback').replace('/', '_')} feedback.zip")

    @api.get("/runs/{run_id}/download/feedback/{sid}.pdf")
    def download_student_pdf(run_id: str, sid: str):
        run = open_run(run_id)
        r = student_or_404(run, sid)
        out = run.dir / "feedback" / "_preview"
        out.mkdir(parents=True, exist_ok=True)
        path = write_student_pdf(r, run.rubric, out / f"{sid}.pdf")
        name = "_".join(x for x in (r.roll_number, r.student_name) if x) or sid
        return FileResponse(path, filename=f"{name}.pdf", media_type="application/pdf",
                            content_disposition_type="inline")

    # ---------- files (page images) ----------

    @api.get("/files/{path:path}")
    def files(path: str):
        target = (work / path).resolve()
        if work.resolve() not in target.parents or not target.is_file():
            raise HTTPException(404, "File not found.")
        return FileResponse(target, headers={"Cache-Control": "private, max-age=86400"})

    app.include_router(api)

    # ---------- the front end ----------

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        """Serve the built React app; unknown paths get index.html so links like /review/<id> work."""
        if full_path.startswith("api/"):
            raise HTTPException(404, "Not found.")
        target = (STATIC_DIR / full_path).resolve()
        if full_path and STATIC_DIR.resolve() in target.parents and target.is_file():
            return FileResponse(target)
        index = STATIC_DIR / "index.html"
        if not index.exists():
            return JSONResponse({"detail": "Front end not built. Run: cd frontend && npm install && npm run build"},
                                status_code=503)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    app.state.jobs = jobs
    app.state.work_dir = work
    return app
