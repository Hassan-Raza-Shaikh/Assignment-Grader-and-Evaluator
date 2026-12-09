"""Tests for the local web API and job runner (DECISIONS D10). No Ollama needed: every test builds its own
small batch in a temporary folder, and jobs use stand-in tasks instead of the model."""

from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from gradeai.api.app import create_app
from gradeai.api.jobs import JobBusy, JobManager
from gradeai.marking.rubric import rubric_problems
from gradeai.marking.schemas import (Criterion, CriterionMark, Flag, GradedQuestion, Question, Rubric,
                                     StudentResult)

H = {"X-Classify": "1"}


def _rubric(approved: bool = True) -> Rubric:
    return Rubric(title="Test quiz", approved=approved, questions=[
        Question(id="1", text="Stack vs queue?", max_marks=2,
                 criteria=[Criterion(id="C1", description="LIFO vs FIFO", marks=2)]),
        Question(id="2", text="Solve 2x = 4", max_marks=2,
                 criteria=[Criterion(id="C1", description="Working", marks=1),
                           Criterion(id="C2", description="x = 2", marks=1)]),
    ])


def _student(sid: str, name: str, page: Path, unread: list[int] | None = None) -> StudentResult:
    return StudentResult(
        student_id=sid, student_name=name, roll_number="2023-001", source_files=[str(page)], pages=1,
        page_images=[str(page)], unread_pages=unread or [], model="test-model",
        questions=[
            GradedQuestion(question_id="1", max_marks=2, awarded=2, answer_text="LIFO and FIFO",
                           criteria=[CriterionMark(criterion_id="C1", awarded=2, reason="Correct.", evidence="LIFO")]),
            GradedQuestion(question_id="2", max_marks=2, awarded=1, answer_text="x = 2",
                           criteria=[CriterionMark(criterion_id="C1", awarded=0, reason="No working."),
                                     CriterionMark(criterion_id="C2", awarded=1, reason="Right answer.")]),
        ])


@pytest.fixture()
def work(tmp_path: Path) -> Path:
    """A work folder with one finished batch of two students (one incomplete)."""
    page = tmp_path / "cache" / "pages" / "p1.png"
    page.parent.mkdir(parents=True)
    Image.new("RGB", (40, 60), "white").save(page)
    run = tmp_path / "runs" / "20261201-120000_test"
    run.mkdir(parents=True)
    results = [_student("ali", "Ali Khan", page), _student("sara", "Sara", page, unread=[1])]
    (run / "results.json").write_text(json.dumps({
        "meta": {"model": "test-model", "created": "2026-12-01T12:00:00"}, "rubric": _rubric().model_dump(),
        "results": [r.model_dump() for r in results],
        "flags": [Flag(student_id="ali", question_id="2", kind="low_confidence", detail="unsure").model_dump()],
    }), encoding="utf-8")
    return tmp_path


@pytest.fixture()
def client(work: Path) -> TestClient:
    return TestClient(create_app(work))


RUN = "20261201-120000_test"


# ---------- safety ----------

def test_changes_need_the_app_header(client):
    assert client.post(f"/api/runs/{RUN}/students/ali/reviewed", json={"done": True}).status_code == 403
    assert client.post(f"/api/runs/{RUN}/students/ali/reviewed", json={"done": True}, headers=H).status_code == 200


def test_unknown_host_names_are_refused(client):
    assert client.get("/api/runs", headers={"host": "attacker.example"}).status_code == 400


def test_files_cannot_escape_the_work_folder(client, work):
    (work.parent / "secret.txt").write_text("no")
    assert client.get("/api/files/../secret.txt").status_code == 404
    assert client.get("/api/files/cache/pages/p1.png").status_code == 200


def test_unknown_batch_is_404_not_a_crash(client, work):
    (work.parent / "secret.txt").write_text("no")
    # Encoded dots, because the HTTP client would otherwise tidy ".." away before it reaches the server.
    assert client.get("/api/runs/%2E%2E").status_code == 404
    assert client.get("/api/files/%2E%2E/secret.txt").status_code == 404
    assert client.get("/api/runs/nope").status_code == 404


# ---------- batches ----------

def test_batch_list_and_detail(client):
    runs = client.get("/api/runs").json()
    assert runs[0]["id"] == RUN and runs[0]["student_count"] == 2 and runs[0]["incomplete"] == 1
    assert runs[0]["average"] == 3.0  # only the complete student counts
    detail = client.get(f"/api/runs/{RUN}").json()
    assert detail["students"][0]["page_urls"] == ["/api/files/cache/pages/p1.png"]  # no absolute paths
    assert detail["flags"][0]["label"] == "Model unsure"


def test_mark_change_needs_reason_and_is_logged(client, work):
    body = {"student_id": "ali", "question_id": "2", "criterion_id": "C1", "marks": 1, "reason": " "}
    assert client.post(f"/api/runs/{RUN}/marks", json=body, headers=H).status_code == 422
    body["reason"] = "Working is on the back of the page"
    detail = client.post(f"/api/runs/{RUN}/marks", json=body, headers=H).json()
    ali = next(s for s in detail["students"] if s["student_id"] == "ali")
    assert ali["total"] == 4.0
    saved = json.loads((work / "runs" / RUN / "results.json").read_text())
    assert saved["overrides"][0]["old"] == 0 and saved["overrides"][0]["new"] == 1
    assert (work / "runs" / RUN / "marks.xlsx").exists()


def test_mark_change_is_capped_at_the_criterion_marks(client):
    body = {"student_id": "ali", "question_id": "2", "criterion_id": "C2", "marks": 9, "reason": "typo test"}
    detail = client.post(f"/api/runs/{RUN}/marks", json=body, headers=H).json()
    ali = next(s for s in detail["students"] if s["student_id"] == "ali")
    assert ali["questions"][1]["criteria"][1]["awarded"] == 1.0


def test_identity_fix_and_reviewed_state_persist(client, work):
    client.post(f"/api/runs/{RUN}/students/sara/identity", json={"student_name": "Sara Ahmed", "roll_number": "2023-9"}, headers=H)
    client.post(f"/api/runs/{RUN}/students/sara/reviewed", json={"done": True}, headers=H)
    saved = json.loads((work / "runs" / RUN / "results.json").read_text())
    assert saved["results"][1]["student_name"] == "Sara Ahmed"
    assert saved["overrides"][-1]["field"] == "identity"
    assert saved["reviewed"] == ["sara"]


def test_confirming_identity_clears_its_flag(client, work):
    path = work / "runs" / RUN / "results.json"
    data = json.loads(path.read_text())
    data["flags"].append(Flag(student_id="sara", kind="identity", detail="name not found").model_dump())
    path.write_text(json.dumps(data))
    # Saving the same name is a confirmation: the flag goes, but nothing is logged as a change.
    detail = client.post(f"/api/runs/{RUN}/students/sara/identity", json={"student_name": "Sara", "roll_number": "2023-001"}, headers=H).json()
    assert [f["kind"] for f in detail["flags"]] == ["low_confidence"] and detail["overrides"] == []


def test_remove_moves_batch_to_trash(client, work):
    assert client.delete(f"/api/runs/{RUN}", headers=H).status_code == 200
    assert not (work / "runs" / RUN).exists() and (work / "trash" / RUN / "results.json").exists()


def test_student_pdf_download(client):
    r = client.get(f"/api/runs/{RUN}/download/feedback/ali.pdf")
    assert r.status_code == 200 and r.content[:4] == b"%PDF"


# ---------- rubrics ----------

def test_rubric_problems_catch_bad_sums_and_blank_labels():
    bad = _rubric()
    bad.questions[0].max_marks = 3
    bad.questions[1].id = ""
    problems = " ".join(rubric_problems(bad))
    assert "add up to 2 but the question is worth 3" in problems and "needs a label" in problems
    assert rubric_problems(_rubric()) == []


def test_approving_saves_once(client, work):
    body = {"rubric": _rubric(approved=False).model_dump()}
    first = client.post("/api/rubrics", json=body, headers=H).json()
    second = client.post("/api/rubrics", json=body, headers=H).json()
    assert first["id"] == second["id"] and len(list((work / "rubrics").glob("*.json"))) == 1
    assert client.get("/api/rubrics").json()[0]["total_marks"] == 4


def test_approving_a_broken_rubric_returns_the_problems(client):
    bad = _rubric()
    bad.questions[0].criteria[0].marks = 5
    r = client.post("/api/rubrics", json={"rubric": bad.model_dump()}, headers=H)
    assert r.status_code == 422 and r.json()["detail"]["problems"]


# ---------- scripts folder ----------

def test_scan_groups_files_and_flags_the_question_paper(client, tmp_path):
    root = tmp_path / "scripts"
    (root / "Ali").mkdir(parents=True)
    for i in (1, 2):
        Image.new("RGB", (30, 30)).save(root / "Ali" / f"p{i}.jpg")
    Image.new("RGB", (30, 30)).save(root / "question_paper.png")
    (root / "notes.txt").write_text("x")
    data = client.post("/api/scan", json={"folder": str(root)}, headers=H).json()
    subs = {s["id"]: s for s in data["submissions"]}
    assert subs["Ali"]["pages"] == 2 and not subs["Ali"]["likely_not_script"]
    assert data["skipped"] == ["notes.txt"]
    assert any(s["likely_not_script"] for s in data["submissions"] if s["id"] != "Ali")


def test_upload_keeps_subfolders_and_blocks_zip_slip(client, work):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Sara/p1.jpg", b"img")
        z.writestr("../../escape.jpg", b"bad")
    files = [("files", ("Ali/p1.jpg", b"img", "image/jpeg")), ("files", ("batch.zip", buf.getvalue(), "application/zip"))]
    folder = Path(client.post("/api/uploads", files=files, headers=H).json()["folder"])
    assert (folder / "Ali" / "p1.jpg").exists() and (folder / "Sara" / "p1.jpg").exists()
    assert not (work / "escape.jpg").exists() and not (work.parent / "escape.jpg").exists()


# ---------- jobs ----------

def _wait(jobs: JobManager, job_id: str, timeout: float = 5.0):
    end = time.time() + timeout
    while time.time() < end:
        job = jobs.get(job_id)
        if job.status not in ("queued", "running"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_job_runs_reports_progress_and_finishes(tmp_path):
    jobs = JobManager(tmp_path / "jobs")

    def task(job, report):
        for i in range(3):
            report((i + 1) / 3, f"step {i + 1}")
        return "run-1"

    job = _wait(jobs, jobs.start("grade", "t", {}, task).id)
    assert job.status == "done" and job.run_id == "run-1" and job.log[-1].endswith("step 3")


def test_only_one_job_at_a_time_and_stop_works(tmp_path):
    jobs = JobManager(tmp_path / "jobs")

    def slow(job, report):
        for _ in range(500):
            report(0.1, "working")
            time.sleep(0.01)

    job = jobs.start("grade", "slow", {}, slow)
    with pytest.raises(JobBusy):
        jobs.start("grade", "second", {}, slow)
    assert jobs.cancel(job.id)
    assert _wait(jobs, job.id).status == "cancelled"


def test_failed_job_keeps_the_error(tmp_path):
    jobs = JobManager(tmp_path / "jobs")

    def broken(job, report):
        raise ValueError("folder vanished")

    job = _wait(jobs, jobs.start("grade", "b", {}, broken).id)
    assert job.status == "failed" and "folder vanished" in job.error


def test_job_running_when_server_stopped_is_marked_interrupted(tmp_path):
    folder = tmp_path / "jobs"
    folder.mkdir()
    (folder / "x.json").write_text(json.dumps({"id": "x", "kind": "grade", "title": "t", "params": {}, "status": "running"}))
    (folder / "broken.json").write_text("{not json")  # must not stop the server from starting
    jobs = JobManager(folder)
    assert jobs.get("x").status == "interrupted" and jobs.active() is None


def test_spa_routes_fall_back_to_index(client):
    r = client.get("/review/anything")
    assert r.status_code in (200, 503)  # 503 only if the front end has not been built
    assert client.get("/api/does-not-exist").status_code == 404


def test_detail_carries_risk_and_pages(client):
    detail = client.get(f"/api/runs/{RUN}").json()
    ali = next(s for s in detail["students"] if s["student_id"] == "ali")
    assert [q["risk"] for q in ali["questions"]] == ["none", "high"]  # Q2 has a 'model unsure' flag; Q1 full marks
    assert ali["risk_score"] == 10 and ali["questions"][0]["pages"] == []  # old batches have no page lists
    assert detail["remark_candidates"] == 0


def test_remark_uses_corrections_and_keeps_instructor_marks(tmp_path, monkeypatch):
    """The instructor corrects one student; the rest are marked again with that as an example (D12)."""
    from gradeai.marking import review
    from gradeai.marking.review import Run
    from gradeai.marking.schemas import QuestionGrade
    page = tmp_path / "p1.png"
    Image.new("RGB", (40, 60), "white").save(page)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    students = [_student(s, s.title(), page) for s in ("ali", "sara", "omar")]
    (run_dir / "results.json").write_text(json.dumps({
        "meta": {"model": "m"}, "rubric": _rubric().model_dump(), "results": [r.model_dump() for r in students],
        "flags": [], "reviewed": ["omar"]}), encoding="utf-8")
    run = Run(run_dir)
    run.override("ali", "2", "C1", 1, "Working 2x = 4 -> x = 2 is enough", "Dr A")
    assert run.remark_candidates() == 1  # sara's Q2 only: ali was corrected, omar is reviewed
    seen = []

    def fake_grade(q, text, notes, model=None, cache_dir=None, corrections=None):
        seen.append((q.id, text, corrections))
        return QuestionGrade(question_id=q.id, confidence="high", criteria=[
            CriterionMark(criterion_id="C1", awarded=1, reason="Working shown, as the instructor allows."),
            CriterionMark(criterion_id="C2", awarded=1, reason="Right answer.")])

    monkeypatch.setattr(review, "grade_answer", fake_grade)
    monkeypatch.setattr(review, "check_model", lambda m: None)
    assert run.remark_with_corrections() == 1
    assert len(seen) == 1 and seen[0][2][0]["reason"].startswith("Working 2x")
    assert seen[0][2][0]["answer"] == "x = 2"  # the corrected student's answer goes along as the example
    sara = run.student("sara")
    assert sara.total == 4 and run.student("omar").total == 3  # reviewed student untouched
    assert run.student("ali").questions[1].criteria[0].reason.endswith("is enough]")  # instructor mark kept
    assert run.meta["remarks"][0]["parts_changed"] == 1


def test_correction_examples_in_the_prompt():
    from gradeai.marking.grader import format_corrections
    q = _rubric().questions[1]
    text = format_corrections([{"criterion_id": "C1", "answer": "x = 2", "old": 0, "new": 1, "reason": "enough"}], q)
    assert "C1 (Working)" in text and "The model gave 0; the instructor gave 1" in text and "do not copy marks" in text
    assert format_corrections([], q) == ""
