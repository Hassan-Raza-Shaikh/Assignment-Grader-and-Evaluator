"""Load a finished run, apply instructor overrides (logged), and rewrite the workbook."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from gradeai.marking.export import write_workbook
from gradeai.marking.feedback import write_feedback_zip
from gradeai.marking.run import WORK_DIR
from gradeai.marking.schemas import Flag, Rubric, StudentResult


class Run:
    def __init__(self, out_dir: str | Path) -> None:
        self.dir = Path(out_dir)
        data = json.loads((self.dir / "results.json").read_text(encoding="utf-8"))
        self.meta: dict = data["meta"]
        self.rubric = Rubric.model_validate(data["rubric"])
        self.results = [StudentResult.model_validate(r) for r in data["results"]]
        self.flags = [Flag.model_validate(f) for f in data["flags"]]
        self.overrides: list[dict] = data.get("overrides", [])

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

    def save(self) -> Path:
        (self.dir / "results.json").write_text(json.dumps({
            "meta": self.meta, "rubric": self.rubric.model_dump(),
            "results": [r.model_dump() for r in self.results],
            "flags": [f.model_dump() for f in self.flags], "overrides": self.overrides}, indent=2), encoding="utf-8")
        write_feedback_zip(self.results, self.rubric, self.dir)  # student PDFs follow every mark change
        return write_workbook(self.results, self.flags, self.rubric, self.dir / "marks.xlsx")


def list_runs() -> list[Path]:
    runs_dir = WORK_DIR / "runs"
    if not runs_dir.exists():
        return []
    return sorted((p for p in runs_dir.iterdir() if (p / "results.json").exists()), reverse=True)
