"""Load a finished run, apply instructor overrides (logged), retry unread pages, and rewrite the outputs."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable

from gradeai.marking.export import write_workbook
from gradeai.marking.feedback import write_feedback_zip
from gradeai.marking.grader import grade_transcribed, transcribe_submission
from gradeai.marking.ingest import Submission
from gradeai.marking.run import CACHE_DIR, WORK_DIR, check_model, load_scorer
from gradeai.marking.schemas import Flag, Rubric, StudentResult
from gradeai.utils.atomic import write_json_atomic


class Run:
    def __init__(self, out_dir: str | Path) -> None:
        self.dir = Path(out_dir)
        data = json.loads((self.dir / "results.json").read_text(encoding="utf-8"))
        self.meta: dict = data["meta"]
        self.rubric = Rubric.model_validate(data["rubric"])
        self.results = [StudentResult.model_validate(r) for r in data["results"]]
        self.flags = [Flag.model_validate(f) for f in data["flags"]]
        self.overrides: list[dict] = data.get("overrides", [])
        self.reviewed: list[str] = data.get("reviewed", [])  # students the instructor has finished checking

    @property
    def id(self) -> str:
        return self.dir.name

    def student(self, sid: str) -> StudentResult:
        return next(r for r in self.results if r.student_id == sid)

    def override(self, sid: str, qid: str, cid: str, new_marks: float, reason: str, reviewer: str = "Instructor") -> None:
        """Change one criterion's marks; the model's original mark and the reason are kept in the log."""
        q = self.rubric.question(qid)
        cap = next(c.marks for c in q.criteria if c.id == cid)
        new_marks = min(max(float(new_marks), 0.0), cap)
        gq = next(g for g in self.student(sid).questions if g.question_id == qid)
        crit = next(c for c in gq.criteria if c.criterion_id == cid)
        if abs(crit.awarded - new_marks) < 1e-9 and not reason:
            return
        self.overrides.append({"student_id": sid, "question_id": qid, "criterion_id": cid,
                               "old": crit.awarded, "new": new_marks, "reason": reason, "reviewer": reviewer,
                               "time": datetime.now().isoformat(timespec="seconds")})
        crit.awarded = new_marks
        crit.reason = f"{crit.reason} [Changed by {reviewer} to {new_marks:g}: {reason}]".strip()
        gq.awarded = round(sum(c.awarded for c in gq.criteria), 2)

    def set_identity(self, sid: str, name: str, roll: str, reviewer: str = "Instructor") -> None:
        """Fix (or confirm) a name or roll number. A change is logged like a mark change; the id stays the same.
        Either way a person has now checked who this is, so that student's "check who this is" flags are cleared."""
        r = self.student(sid)
        name, roll = name.strip(), roll.strip()
        self.flags = [f for f in self.flags if not (f.student_id == sid and f.kind == "identity")]
        if (name, roll) == (r.student_name, r.roll_number):
            return
        self.overrides.append({"student_id": sid, "field": "identity", "old": f"{r.student_name} | {r.roll_number}",
                               "new": f"{name} | {roll}", "reviewer": reviewer,
                               "time": datetime.now().isoformat(timespec="seconds")})
        r.student_name, r.roll_number = name, roll

    def set_reviewed(self, sid: str, done: bool) -> None:
        self.student(sid)  # raises StopIteration for an unknown id
        if done and sid not in self.reviewed:
            self.reviewed.append(sid)
        elif not done and sid in self.reviewed:
            self.reviewed.remove(sid)

    @property
    def label(self) -> str:
        """Human name for the batch list, e.g. '8 Dec 2026, 06:16 · Sample Quiz · 4 students · qwen3-vl:8b-instruct'."""
        when = self.meta.get("created", "")
        try:
            when = datetime.fromisoformat(when).strftime("%-d %b %Y, %H:%M")
        except ValueError:
            pass
        bits = [when, self.rubric.title or "untitled", f"{len(self.results)} students", self.meta.get("model", "")]
        return " · ".join(b for b in bits if b)

    def incomplete(self) -> list[StudentResult]:
        return [r for r in self.results if not r.complete]

    def retry_incomplete(self, model: str | None = None, use_second_opinion: bool = True,
                         progress: Callable[[str], None] | None = None) -> int:
        """Re-read only the pages that failed and re-grade those students in place. Everything already read
        comes from the cache, and other students' marks and overrides are untouched. Returns how many
        students are now complete."""
        model = model or self.meta["model"]
        check_model(model)
        scorer = load_scorer() if use_second_opinion else None
        fixed = 0
        for i, old in enumerate(self.results):
            if old.complete:
                continue
            pages = [Path(p) for p in old.page_images if Path(p).exists()]
            if not pages:
                continue
            sub = Submission(old.student_id, [Path(f) for f in old.source_files], pages=pages)
            trs, _ = transcribe_submission(sub, self.rubric, model=model, cache_dir=CACHE_DIR, on_step=progress)
            new, flags = grade_transcribed(sub, trs, self.rubric, model=model, cache_dir=CACHE_DIR,
                                           scorer=scorer, on_step=progress)
            # Keep the split note (it came from the file, not from reading) and replace everything else.
            keep = [f for f in self.flags if f.student_id == old.student_id and f.kind == "identity" and "held" in f.detail]
            self.flags = [f for f in self.flags if f.student_id != old.student_id] + keep + flags
            self.results[i] = new
            fixed += new.complete
        self.save()
        return fixed

    def save_record(self) -> None:
        """Write results.json only (fast; used for review progress, which does not change any output file)."""
        write_json_atomic(self.dir / "results.json", {
            "meta": self.meta, "rubric": self.rubric.model_dump(),
            "results": [r.model_dump() for r in self.results],
            "flags": [f.model_dump() for f in self.flags], "overrides": self.overrides, "reviewed": self.reviewed})

    def save(self) -> Path:
        self.save_record()
        write_feedback_zip(self.results, self.rubric, self.dir)  # student PDFs follow every mark change
        return write_workbook(self.results, self.flags, self.rubric, self.dir / "marks.xlsx")


def list_runs(runs_dir: Path | None = None) -> list[Path]:
    """Graded batches, newest first. Model-comparison runs live in WORK_DIR/experiment_runs and are not listed."""
    runs_dir = runs_dir or WORK_DIR / "runs"
    if not runs_dir.exists():
        return []
    return sorted((p for p in runs_dir.iterdir() if (p / "results.json").exists()), reverse=True)


def remove_run(run_dir: Path) -> Path:
    """Move a batch to <work folder>/trash instead of deleting it, so a mis-click can be undone.
    Batches live in <work folder>/runs/<id>, so the trash sits next to the runs folder they came from."""
    trash = run_dir.parent.parent / "trash"
    trash.mkdir(parents=True, exist_ok=True)
    target = trash / run_dir.name
    if target.exists():
        target = trash / f"{run_dir.name}_{datetime.now():%H%M%S}"
    return Path(shutil.move(str(run_dir), str(target)))
