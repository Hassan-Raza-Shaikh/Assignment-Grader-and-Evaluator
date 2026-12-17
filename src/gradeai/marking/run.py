"""Run a whole batch: folder in, Excel workbook out. Used by both the app and scripts/mark_folder.py.

A batch of 50 scripts takes hours, so it must survive failures part-way (D15):
  * each finished student is saved to partial_results.json at once, and a resumed batch skips them;
  * a script that cannot be opened or marked becomes a flagged, incomplete placeholder instead of stopping
    the batch, and "Retry unread pages" (review.Run.retry_incomplete) redoes just that student;
  * several failures in a row mean something is wrong for every script (e.g. Ollama stopped), so the batch
    stops there and can be resumed once it is fixed.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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


# GRADEAI_CACHE_DIR points a run at another reply cache, e.g. an empty one to time uncached marking (D16).
CACHE_DIR = Path(os.environ["GRADEAI_CACHE_DIR"]) if os.environ.get("GRADEAI_CACHE_DIR") else WORK_DIR / "cache"
PARTIAL = "partial_results.json"
STOP_AFTER_FAILURES = 3  # students failing in a row before the batch stops (a systemic problem, not one bad script)
# Students marked at the same time (D16). Pages of one student must be read in order (each page's prompt
# names the question the previous page ended on), so parallel work is across students. Needs Ollama to serve
# parallel requests (OLLAMA_NUM_PARALLEL); default 1 keeps the D15 behaviour.
STUDENT_WORKERS = max(1, int(os.environ.get("GRADEAI_STUDENT_WORKERS", "1")))


def failed_placeholder(sub: Submission, model: str, exc: BaseException, stage: str) -> tuple[StudentResult, Flag]:
    """An incomplete record for a script that could not be processed. Every page counts as unread, so the
    student is never reported as finished, and retry_incomplete knows to redo them."""
    n = max(len(sub.pages), 1)
    res = StudentResult(student_id=sub.student_id, source_files=[str(f) for f in sub.files], pages=len(sub.pages),
                        page_images=[str(p) for p in sub.pages], unread_pages=list(range(1, n + 1)),
                        questions=[], model=model)
    flag = Flag(student_id=sub.student_id, kind="llm_error",
                detail=f"Could not {stage} this script ({type(exc).__name__}: {exc}). The rest of the batch was "
                       "marked. Fix or replace the file if needed, then use Retry unread pages.")
    return res, flag


def load_partial(out_dir: Path, rubric: Rubric, model: str) -> tuple[set[str], list[StudentResult], list[Flag]]:
    """Students finished by an earlier, interrupted attempt at this same batch (same rubric and model)."""
    try:
        data = json.loads((out_dir / PARTIAL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set(), [], []
    if not isinstance(data, dict) or data.get("model") != model or data.get("rubric") != rubric.model_dump(mode="json"):
        return set(), [], []  # a different rubric or model: start again rather than mix two markings
    return (set(data.get("done", [])), [StudentResult.model_validate(r) for r in data.get("results", [])],
            [Flag.model_validate(f) for f in data.get("flags", [])])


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

    # Students already finished by an earlier attempt at this batch (an interrupted or stopped job).
    done_ids, results, flags = load_partial(out_dir, rubric, model)
    failed: list[StudentResult] = []  # placeholders; not saved as done, so a resume tries them again
    failed_flags: list[Flag] = []
    n = len(subs)
    grader.CACHE_STATS.update(hit=0, miss=0)
    if done_ids:
        report(0.0, f"Resuming: {len(done_ids)} of {n} submission(s) already marked")

    def save_partial() -> None:
        write_json_atomic(out_dir / PARTIAL, {
            "model": model, "rubric": rubric.model_dump(mode="json"), "done": sorted(done_ids),
            "results": [r.model_dump() for r in results], "flags": [f.model_dump() for f in flags]})

    # Render every file first: a damaged PDF shows up in seconds, not an hour into the batch, and the
    # page count lets progress move per page instead of per student. A file that will not open is set
    # aside with a flag; the others go on.
    todo: list[Submission] = []
    for i, sub in enumerate(subs):
        if sub.student_id in done_ids:
            continue
        report(0.0, f"Preparing pages: {sub.student_id} ({i + 1}/{n})")
        try:
            render_submission(sub, cache_dir / "pages")
        except Exception as exc:  # noqa: BLE001 - any unreadable file is reported, not fatal
            res, flag = failed_placeholder(sub, model, exc, "open")
            failed.append(res)
            failed_flags.append(flag)
            continue
        todo.append(sub)
    total_steps = sum(len(s.pages) for s in todo) + len(todo) * len(rubric.questions)
    done = 0
    in_a_row = 0
    step_lock = threading.Lock()

    def step(m: str) -> None:
        """Each page read and each question marked is one step; 95% is reached when all are done and the
        last 5% is the cross-student check. Splits add steps, so the fraction is capped."""
        nonlocal done
        with step_lock:
            done += 1
            frac = min(0.95, 0.95 * done / max(total_steps, 1))
        report(frac, m)

    def mark_student(i: int, sub: Submission) -> tuple[list[StudentResult], list[Flag]]:
        report(min(0.95, 0.95 * done / max(total_steps, 1)),
               f"Student {len(done_ids) + i + 1} of {n}: {sub.student_id}")
        trs, read_flags = transcribe_submission(sub, rubric, model=model, cache_dir=cache_dir, on_step=step)
        parts = split_by_identity(sub, trs)  # one file can hold several students
        new: list[StudentResult] = []
        new_flags: list[Flag] = []
        for part, part_trs in parts:
            res, f = grade_transcribed(part, part_trs, rubric, model=model, cache_dir=cache_dir,
                                       scorer=scorer, on_step=step)
            new.append(res)
            new_flags.extend(f)
        new_flags.extend(reread_flags(read_flags, [r.student_id for r in new]))
        return new, new_flags

    def outcomes():
        """(submission, (results, flags) or the exception), one student at a time or STUDENT_WORKERS at once.
        Stop (JobCancelled, a BaseException) is never caught here, so it ends the batch either way."""
        if STUDENT_WORKERS == 1:
            for i, sub in enumerate(todo):
                try:
                    yield sub, mark_student(i, sub)
                except Exception as exc:  # noqa: BLE001 - reported per student below
                    yield sub, exc
            return
        pool = ThreadPoolExecutor(STUDENT_WORKERS)
        try:
            futures = {pool.submit(mark_student, i, sub): sub for i, sub in enumerate(todo)}
            for fut in as_completed(futures):
                exc = fut.exception()
                if exc is not None and not isinstance(exc, Exception):
                    raise exc
                yield futures[fut], exc if exc is not None else fut.result()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    for sub, outcome in outcomes():
        if isinstance(outcome, Exception):  # one bad script must not cost the other 49 their marks
            exc = outcome
            in_a_row += 1
            res, flag = failed_placeholder(sub, model, exc, "mark")
            failed.append(res)
            failed_flags.append(flag)
            if in_a_row >= STOP_AFTER_FAILURES:
                save_partial()
                raise RuntimeError(f"{in_a_row} scripts in a row could not be marked (last: {exc}). This looks like "
                                   f"a problem for every script, e.g. the local model stopped. {len(done_ids)} "
                                   "finished student(s) are saved; fix the cause and resume.") from exc
            continue
        new, new_flags = outcome
        in_a_row = 0
        results.extend(new)
        flags.extend(new_flags)
        done_ids.add(sub.student_id)
        save_partial()
    if STUDENT_WORKERS > 1:  # finished out of order; put students back in folder order
        order = {s.student_id: k for k, s in enumerate(subs)}
        results.sort(key=lambda r: order.get(r.student_id, len(order)))

    results.extend(failed)
    flags.extend(failed_flags)
    flags.extend(near_duplicate_flags(results, rubric))
    if consistency_check:
        flags.extend(review_flags(results, rubric, model=model, on_step=lambda m: report(0.97, m)))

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
    # Results first, then the files made from them: a failed export must not lose a finished batch (D16).
    xlsx = write_workbook(results, flags, rubric, out_dir / "marks.xlsx")
    write_feedback_zip(results, rubric, out_dir)
    (out_dir / PARTIAL).unlink(missing_ok=True)
    report(1.0, "Done")
    return {"xlsx": xlsx, "out_dir": out_dir, "results": results, "flags": flags, "meta": meta}
