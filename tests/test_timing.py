"""The timing log and its summary (D16)."""

import json

from gradeai.marking import llm
from gradeai.marking.timing import summarise, table


def test_summary_splits_time_by_stage():
    recs = [
        {"stage": "transcribe", "wall_s": 60, "prompt_s": 20, "reply_s": 40, "prompt_tokens": 1500, "reply_tokens": 800},
        {"stage": "transcribe", "wall_s": 40, "prompt_s": 20, "reply_s": 20, "prompt_tokens": 1500, "reply_tokens": 400},
        {"stage": "grade", "wall_s": 100, "prompt_s": 10, "reply_s": 90, "prompt_tokens": 900, "reply_tokens": 900},
    ]
    s = summarise(recs)
    assert s["calls"] == 3 and s["model_s"] == 200
    assert s["stages"]["transcribe"]["mean_s"] == 50 and s["stages"]["transcribe"]["share"] == 0.5
    assert s["stages"]["grade"]["reply_tokens_per_s"] == 10
    assert "| grade | 1 |" in table(s)


def test_ask_logs_counts_but_no_text(tmp_path, monkeypatch):
    log = tmp_path / "calls.jsonl"
    monkeypatch.setattr(llm, "TIMING_LOG", str(log))

    def fake_chat(payload, timeout):
        llm._keep_stats({"prompt_eval_count": 10, "prompt_eval_duration": 2e9, "eval_count": 5, "eval_duration": 1e9})
        return '{"text": "secret student answer"}', "", False

    monkeypatch.setattr(llm, "_chat", fake_chat)
    from pydantic import BaseModel

    class Reply(BaseModel):
        text: str

    assert llm.ask("a prompt with student work", Reply, stage="grade").text == "secret student answer"
    rec = json.loads(log.read_text())
    assert rec["stage"] == "grade" and rec["prompt_tokens"] == 10 and rec["prompt_s"] == 2.0
    assert "secret" not in log.read_text() and "student work" not in log.read_text()


def test_a_problem_is_marked_in_one_call_and_a_part_it_skips_is_marked_alone(monkeypatch):
    """D16: GRADE_GROUP=problem. The group reply leaves out 2b, so 2b is asked on its own."""
    from gradeai.marking import grader
    from gradeai.marking.schemas import Criterion, CriterionMark, GroupGrade, Question, QuestionGrade

    qs = [Question(id=i, text=f"Part {i}", max_marks=2, criteria=[Criterion(id="C1", description="right", marks=2)])
          for i in ("2a", "2b")]
    calls = []

    def fake_ask(prompt, schema, **kw):
        calls.append(kw.get("stage"))
        if schema is GroupGrade:
            assert "=== Part 2a" in prompt and "=== Part 2b" in prompt
            return GroupGrade(parts=[QuestionGrade(question_id="2a", criteria=[
                CriterionMark(criterion_id="C1", awarded=5, reason="ok")])])
        return QuestionGrade(question_id="2b", criteria=[CriterionMark(criterion_id="C1", awarded=1, reason="half")])

    monkeypatch.setattr(grader, "ask", fake_ask)
    out = grader.grade_group(qs, ["answer a", "answer b"])
    assert calls == ["grade_group", "grade"]
    assert [g.question_id for g in out] == ["2a", "2b"]
    assert out[0].criteria[0].awarded == 2  # capped at the criterion's marks
    assert out[1].criteria[0].awarded == 1
    assert grader.problem_of("3.2") == "3" and grader.problem_of("3(b)") == "3" and grader.problem_of("q") == "q"


def test_serve_points_marking_at_private_parallel_ollama(monkeypatch):
    """D16: the app starts its own Ollama with parallel slots and sends every model call there."""
    import importlib.util
    import sys
    from pathlib import Path

    from gradeai.marking import llm, run
    spec = importlib.util.spec_from_file_location("serve_script", Path(__file__).parents[1] / "scripts" / "serve.py")
    serve = importlib.util.module_from_spec(spec)
    sys.modules["serve_script"] = serve
    spec.loader.exec_module(serve)
    started = {}

    class FakeServer:
        def terminate(self):
            pass

    def fake_start(slots, log, port):
        started.update(slots=slots, port=port)
        return FakeServer()

    monkeypatch.setattr(serve, "start_parallel_server", fake_start)
    monkeypatch.setattr(serve.shutil, "which", lambda _: "/usr/bin/ollama")
    monkeypatch.setattr(serve.atexit, "register", lambda f: None)
    monkeypatch.setattr(llm, "OLLAMA_URL", llm.OLLAMA_URL)
    monkeypatch.setattr(llm, "FIXED_CTX", 0)
    monkeypatch.setattr(run, "STUDENT_WORKERS", 1)
    serve.use_parallel_ollama(1)
    assert started == {} and run.STUDENT_WORKERS == 1
    serve.use_parallel_ollama(3)
    assert started == {"slots": 3, "port": 11436}
    assert llm.OLLAMA_URL == "http://127.0.0.1:11436" and llm.FIXED_CTX == 16384 and run.STUDENT_WORKERS == 3
