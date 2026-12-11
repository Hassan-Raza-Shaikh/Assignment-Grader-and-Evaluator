"""Run a whole batch: folder in, Excel workbook out. Used by both the app and scripts/mark_folder.py."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from gradeai.marking import grader
from gradeai.marking.consistency import near_duplicate_flags, review_flags
from gradeai.marking.export import write_workbook
from gradeai.marking.feedback import write_feedback_zip
from gradeai.marking.grader import grade_transcribed, reread_flags, split_by_identity, transcribe_submission
from gradeai.marking.ingest import Submission, find_submissions, render_submission
from gradeai.marking.llm import DEFAULT_MODEL, LLMError, list_local_models, unload_other_models
from gradeai.marking.schemas import Flag, Rubric, StudentResult
from gradeai.utils.atomic import write_json_atomic
from gradeai.utils.paths import DATA_DIR

WORK_DIR = DATA_DIR / "marking"  # git-ignored: rendered pages, cached model replies, outputs


CACHE_DIR = WORK_DIR / "cache"


def load_scorer():
    """The trained research model used as a second opinion, or None if its weights are not on this computer."""
    from gradeai.marking.second_opinion import TrainedScorer, default_run
    found = default_run()
    return TrainedScorer(found[0], temperature=found[1]) if found else None


def check_model(model: str) -> None:
    """Fail before any work if the model is missing (e.g. a typo), and free memory held by other models."""
    installed = list_local_models()
    if model not in installed and f"{model}:latest" not in installed:
        raise LLMError(f"Model '{model}' is not installed. Installed: {', '.join(installed) or 'none'}. "
                       f"Run: ollama pull {model}")
    unload_other_models(keep=model)


def run_batch(
    folder: str | Path,
    rubric: Rubric,
    model: str = DEFAULT_MODEL,
    out_dir: str | Path | None = None,
    submissions: list[Submission] | None = None,
    use_second_opinion: bool = True,
    consistency_check: bool = True,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """Grade every submission under `folder` against an approved rubric and write the workbook."""
    if not rubric.approved:
        raise ValueError("Approve the rubric before grading.")
    check_model(model)
    report = progress or (lambda _f, _m: None)
    started = time.time()
    subs = submissions if submissions is not None else find_submissions(folder)
    if not subs:
        raise ValueError(f"No PDFs or images found under {folder}")
    cache_dir = CACHE_DIR
    out_dir = Path(out_dir) if out_dir else WORK_DIR / "runs" / f"{datetime.now():%Y%m%d-%H%M%S}_{model.replace(':', '_')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    scorer = load_scorer() if use_second_opinion else None

    results: list[StudentResult] = []
    flags: list[Flag] = []
    n = len(subs)
    grader.CACHE_STATS.update(hit=0, miss=0)

    # Render every file first: a damaged PDF fails here in seconds, not an hour into the batch, and the
    # page count lets progress move per page instead of per student.
    for i, sub in enumerate(subs):
        report(0.0, f"Preparing pages: {sub.student_id} ({i + 1}/{n})")
        render_submission(sub, cache_dir / "pages")
    total_steps = sum(len(s.pages) for s in subs) + n * len(rubric.questions)
    done = 0

    def step(m: str) -> None:
        """Each page read and each question marked is one step; 95% is reached when all are done and the
        last 5% is the cross-student check. Splits add steps, so the fraction is capped."""
        nonlocal done
        done += 1
        report(min(0.95, 0.95 * done / max(total_steps, 1)), m)

    for i, sub in enumerate(subs):
        report(min(0.95, 0.95 * done / max(total_steps, 1)), f"Student {i + 1} of {n}: {sub.student_id}")
        trs, read_flags = transcribe_submission(sub, rubric, model=model, cache_dir=cache_dir, on_step=step)
        parts = split_by_identity(sub, trs)  # one file can hold several students
        for part, part_trs in parts:
            res, f = grade_transcribed(part, part_trs, rubric, model=model, cache_dir=cache_dir,
                                       scorer=scorer, on_step=step)
            results.append(res)
            flags.extend(f)
        flags.extend(reread_flags(read_flags, [r.student_id for r in results[-len(parts):]]))
        write_json_atomic(out_dir / "partial_results.json", [r.model_dump() for r in results])

    flags.extend(near_duplicate_flags(results, rubric))
    if consistency_check:
        flags.extend(review_flags(results, rubric, model=model, on_step=lambda m: report(0.97, m)))

    xlsx = write_workbook(results, flags, rubric, out_dir / "marks.xlsx")
    write_feedback_zip(results, rubric, out_dir)
    meta = {
        "folder": str(folder), "model": model, "students": len(results), "files_or_folders": n,
        "pages": sum(r.pages for r in results), "flags": len(flags),
        "second_opinion_model": scorer.name if scorer else None,
        "seconds": round(time.time() - started, 1),
        "cached_replies": grader.CACHE_STATS["hit"], "new_replies": grader.CACHE_STATS["miss"], "created": datetime.now().isoformat(timespec="seconds"),
    }
    write_json_atomic(out_dir / "results.json", {
        "meta": meta, "rubric": rubric.model_dump(), "results": [r.model_dump() for r in results],
        "flags": [f.model_dump() for f in flags]})
    (out_dir / "partial_results.json").unlink(missing_ok=True)
    report(1.0, "Done")
    return {"xlsx": xlsx, "out_dir": out_dir, "results": results, "flags": flags, "meta": meta}
