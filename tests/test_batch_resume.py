"""A long batch must survive failures part-way (DECISIONS D15). No Ollama: reading and marking are stand-ins
that record which students they were asked to do."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gradeai.api.jobs import JobCancelled
from gradeai.marking import run as run_module
from gradeai.marking.ingest import Submission
from gradeai.marking.schemas import Criterion, CriterionMark, GradedQuestion, Question, Rubric, StudentResult


def _rubric(title: str = "Quiz") -> Rubric:
    return Rubric(title=title, approved=True, questions=[
        Question(id="1", text="Stack vs queue?", max_marks=2,
                 criteria=[Criterion(id="C1", description="LIFO vs FIFO", marks=2)])])


class Fake:
    """Stands in for the model. `fail` maps a student id to the exception their marking raises."""

    def __init__(self, fail: dict[str, BaseException] | None = None, open_fail: set[str] | None = None):
        self.fail, self.open_fail = fail or {}, open_fail or set()
        self.read: list[str] = []

    def render(self, sub, _cache):
        if sub.student_id in self.open_fail:
            raise ValueError("damaged PDF")
        sub.pages = [Path(f"/tmp/{sub.student_id}_p1.png")]
        return sub

    def transcribe(self, sub, rubric, **_kw):
        self.read.append(sub.student_id)
        if sub.student_id in self.fail:
            raise self.fail[sub.student_id]
        return [None], []

    @staticmethod
    def grade(sub, _trs, rubric, model, **_kw):
        q = GradedQuestion(question_id="1", max_marks=2, awarded=2, answer_text="LIFO, FIFO",
                           criteria=[CriterionMark(criterion_id="C1", awarded=2, reason="Correct.")])
        return StudentResult(student_id=sub.student_id, source_files=[str(f) for f in sub.files], pages=1,
                             page_images=[str(p) for p in sub.pages], questions=[q], model=model), []


@pytest.fixture()
def fake(monkeypatch):
    def install(f: Fake) -> Fake:
        monkeypatch.setattr(run_module, "check_model", lambda m: None)
        monkeypatch.setattr(run_module, "render_submission", f.render)
        monkeypatch.setattr(run_module, "transcribe_submission", f.transcribe)
        monkeypatch.setattr(run_module, "grade_transcribed", f.grade)
        monkeypatch.setattr(run_module, "split_by_identity", lambda sub, trs: [(sub, trs)])
        return f
    return install


def _subs(*ids: str) -> list[Submission]:
    return [Submission(i, [Path(f"/tmp/{i}.pdf")]) for i in ids]


def _batch(tmp_path, subs, rubric=None):
    return run_module.run_batch(tmp_path, rubric or _rubric(), model="m", out_dir=tmp_path / "run",
                                submissions=subs, use_second_opinion=False, consistency_check=False)


def test_one_bad_script_is_flagged_and_the_rest_are_marked(tmp_path, fake):
    fake(Fake(fail={"S2": KeyError("odd reply")}, open_fail={"S4"}))
    out = _batch(tmp_path, _subs("S1", "S2", "S3", "S4"))
    by_id = {r.student_id: r for r in out["results"]}
    assert set(by_id) == {"S1", "S2", "S3", "S4"}
    assert by_id["S1"].complete and by_id["S3"].complete
    assert not by_id["S2"].complete and not by_id["S4"].complete  # never reported as finished marks
    details = {f.student_id: f.detail for f in out["flags"] if f.kind == "llm_error"}
    assert "Could not mark" in details["S2"] and "Could not open" in details["S4"]
    assert (tmp_path / "run" / "results.json").exists()
    assert not (tmp_path / "run" / run_module.PARTIAL).exists()


def test_a_stopped_batch_resumes_without_redoing_finished_students(tmp_path, fake):
    first = fake(Fake(fail={"S3": JobCancelled()}))  # Stop pressed while S3 is being read
    with pytest.raises(JobCancelled):  # Stop is never swallowed by the per-student error handling
        _batch(tmp_path, _subs("S1", "S2", "S3", "S4"))
    assert first.read == ["S1", "S2", "S3"]
    saved = json.loads((tmp_path / "run" / run_module.PARTIAL).read_text())
    assert saved["done"] == ["S1", "S2"]

    second = fake(Fake())
    out = _batch(tmp_path, _subs("S1", "S2", "S3", "S4"))
    assert second.read == ["S3", "S4"]  # S1 and S2 came from the saved progress
    assert sorted(r.student_id for r in out["results"]) == ["S1", "S2", "S3", "S4"]


def test_saved_progress_from_a_different_rubric_is_not_reused(tmp_path, fake):
    fake(Fake(fail={"S2": JobCancelled()}))
    with pytest.raises(JobCancelled):
        _batch(tmp_path, _subs("S1", "S2"))
    again = fake(Fake())
    _batch(tmp_path, _subs("S1", "S2"), rubric=_rubric("Edited quiz"))
    assert again.read == ["S1", "S2"]


def test_failures_in_a_row_stop_the_batch_and_keep_finished_students(tmp_path, fake):
    boom = ConnectionError("model not responding")
    fake(Fake(fail={s: boom for s in ("S2", "S3", "S4")}))
    with pytest.raises(RuntimeError, match="in a row"):
        _batch(tmp_path, _subs("S1", "S2", "S3", "S4", "S5"))
    saved = json.loads((tmp_path / "run" / run_module.PARTIAL).read_text())
    assert saved["done"] == ["S1"]  # failed students are not saved as done, so a resume tries them again

    again = fake(Fake())
    _batch(tmp_path, _subs("S1", "S2", "S3", "S4", "S5"))
    assert again.read == ["S2", "S3", "S4", "S5"]


def test_retry_opens_a_script_that_never_opened_and_marks_it(tmp_path, monkeypatch):
    from gradeai.marking import review
    f = Fake()
    sub = Submission("S9", [Path("/tmp/S9.pdf")])
    placeholder, flag = run_module.failed_placeholder(sub, "m", ValueError("damaged PDF"), "open")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "results.json").write_text(json.dumps({
        "meta": {"model": "m"}, "rubric": _rubric().model_dump(), "results": [placeholder.model_dump()],
        "flags": [flag.model_dump()]}), encoding="utf-8")
    for name, fn in (("check_model", lambda m: None), ("load_scorer", lambda: None), ("render_submission", f.render),
                     ("transcribe_submission", f.transcribe), ("grade_transcribed", f.grade)):
        monkeypatch.setattr(review, name, fn)
    run = review.Run(run_dir)
    assert run.incomplete() and run.retry_incomplete() == 1
    assert f.read == ["S9"] and run.results[0].complete and run.results[0].total == 2
    assert not [x for x in run.flags if x.kind == "llm_error"]  # the old failure note is replaced


def test_students_marked_in_parallel_give_the_same_batch_in_folder_order(tmp_path, fake, monkeypatch):
    """D16: GRADEAI_STUDENT_WORKERS marks several students at once; a failure is still flagged per student
    and the results come back in folder order, whatever order the threads finished in."""
    monkeypatch.setattr(run_module, "STUDENT_WORKERS", 3)
    f = fake(Fake(fail={"S3": KeyError("odd reply")}))
    out = _batch(tmp_path, _subs("S1", "S2", "S3", "S4", "S5"))
    assert sorted(f.read) == ["S1", "S2", "S3", "S4", "S5"]
    marked = [r.student_id for r in out["results"] if r.complete]
    assert marked == ["S1", "S2", "S4", "S5"]
    assert any(fl.student_id == "S3" and "Could not mark" in fl.detail for fl in out["flags"])


def test_stop_during_a_parallel_batch_still_stops(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(run_module, "STUDENT_WORKERS", 2)
    fake(Fake(fail={"S2": JobCancelled()}))
    with pytest.raises(JobCancelled):
        _batch(tmp_path, _subs("S1", "S2", "S3", "S4"))
