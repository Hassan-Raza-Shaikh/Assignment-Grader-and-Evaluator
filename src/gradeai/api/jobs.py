"""Background jobs (grading a batch, retrying unread pages) that survive a closed tab and a server restart.

Why a job runner: grading takes minutes to hours, far longer than a web request should stay open. The
browser starts a job, then asks for its progress every second or so. Only one job runs at a time because
there is one local model; a second request gets a clear "busy" answer instead of slowing both down.

Every change to a job is written to data/marking/jobs/<id>.json. If the server stops while a job is
running, that job is marked "interrupted" on the next start and can be resumed: pages already read come
from the model-reply cache, so a resume only redoes the unfinished work.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from gradeai.utils.atomic import write_json_atomic

ACTIVE = ("queued", "running")
LOG_LINES = 200  # keep the last lines of progress messages for the progress screen


class JobCancelled(BaseException):
    """Raised inside the job's own thread when the instructor presses Stop. A BaseException, so the
    batch's per-student `except Exception` (one bad script must not stop the rest) never swallows Stop."""


class JobBusy(RuntimeError):
    """Another job is still running."""


@dataclass
class Job:
    id: str
    kind: str  # "grade" | "retry" | "remark"
    title: str
    params: dict
    status: str = "queued"  # queued, running, done, failed, cancelled, interrupted
    progress: float = 0.0  # 0..1
    message: str = ""
    log: list[str] = field(default_factory=list)
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    started: float | None = None  # epoch seconds, for elapsed time and a rough time left
    finished: float | None = None
    run_id: str | None = None  # the batch this job writes or changes
    error: str = ""
    resumed_by: str | None = None

    def public(self) -> dict:
        d = asdict(self)
        d.pop("params", None)  # holds the whole rubric; the browser does not need it here
        now = self.finished or time.time()
        d["elapsed"] = round(now - self.started, 1) if self.started else 0.0
        # A rough estimate only: cached pages finish instantly, so early estimates are pessimistic.
        d["eta"] = (round(d["elapsed"] / self.progress * (1 - self.progress))
                    if self.status == "running" and self.progress >= 0.05 else None)
        return d


Task = Callable[[Job, Callable[[float | None, str], None]], str | None]


class JobManager:
    def __init__(self, jobs_dir: Path) -> None:
        self.dir = Path(jobs_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cancel: set[str] = set()
        self._jobs: dict[str, Job] = {}
        for path in sorted(self.dir.glob("*.json")):
            try:
                job = Job(**json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, TypeError):
                continue  # a damaged job file should not stop the server from starting
            if job.status in ACTIVE:  # the server stopped while this was running
                job.status, job.message = "interrupted", "Stopped when the app closed. Resume to continue."
                self._save(job)
            self._jobs[job.id] = job

    # ---------- reading ----------

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def active(self) -> Job | None:
        return next((j for j in self._jobs.values() if j.status in ACTIVE), None)

    def recent(self, n: int = 20) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)[:n]

    # ---------- changing ----------

    def start(self, kind: str, title: str, params: dict, task: Task, run_id: str | None = None) -> Job:
        with self._lock:
            busy = self.active()
            if busy is not None:
                raise JobBusy(f"'{busy.title}' is still running. Wait for it to finish or stop it first.")
            job = Job(id=f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}", kind=kind, title=title,
                      params=params, run_id=run_id)
            self._jobs[job.id] = job
            self._save(job)
        threading.Thread(target=self._run, args=(job, task), daemon=True, name=f"job-{job.id}").start()
        return job

    def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.status not in ACTIVE:
            return False
        self._cancel.add(job_id)
        job.message = "Stopping after the current step…"
        self._save(job)
        return True

    def mark_resumed(self, old: Job, new: Job) -> None:
        old.resumed_by = new.id
        self._save(old)

    # ---------- inside the worker thread ----------

    def _run(self, job: Job, task: Task) -> None:
        job.status, job.started = "running", time.time()
        last_save = 0.0

        def report(fraction: float | None, message: str) -> None:
            nonlocal last_save
            if job.id in self._cancel:
                raise JobCancelled()
            if fraction is not None:
                job.progress = max(job.progress, min(float(fraction), 1.0))  # never moves backwards
            if message and message != job.message:
                job.message = message
                job.log = (job.log + [f"{datetime.now():%H:%M:%S}  {message}"])[-LOG_LINES:]
            if time.time() - last_save > 1.0:  # progress is frequent; the file only needs to be roughly current
                self._save(job)
                last_save = time.time()

        try:
            run_id = task(job, report)
            job.run_id = run_id or job.run_id
            job.status, job.progress, job.message = "done", 1.0, "Finished."
        except JobCancelled:
            job.status, job.message = "cancelled", "Stopped. Resume to continue from where it stopped."
        except Exception as exc:  # any failure must end up on screen, not only in a terminal
            job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
            job.message = str(exc) or type(exc).__name__
            job.log = (job.log + [traceback.format_exc(limit=3)])[-LOG_LINES:]
        finally:
            job.finished = time.time()
            self._cancel.discard(job.id)
            self._save(job)

    def _save(self, job: Job) -> None:
        write_json_atomic(self.dir / f"{job.id}.json", asdict(job))
