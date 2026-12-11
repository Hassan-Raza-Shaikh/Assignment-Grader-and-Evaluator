"""The held-out test is scored by gradeai.marking.evaluate, so its arithmetic and anonymity are tested here."""

import json

from gradeai.marking.evaluate import evaluate_results_file, evaluate_run, load_instructor_marks
from gradeai.marking.schemas import CriterionMark, Flag, GradedQuestion, StudentResult


def _q(qid, awarded, max_marks=2.0, text="some working"):
    return GradedQuestion(question_id=qid, max_marks=max_marks, awarded=awarded, answer_text=text,
                          criteria=[CriterionMark(criterion_id="c1", awarded=awarded, reason="r", evidence="")])


def _res(sid, qs, files=None, roll=""):
    return StudentResult(student_id=sid, roll_number=roll, source_files=files or [f"{sid}.pdf"], pages=1,
                         questions=qs, model="m")


def test_long_and_wide_csv_read_the_same(tmp_path):
    (tmp_path / "long.csv").write_text("student,part,marks\n2024001,1a,2\n2024001,1b,0.5\n2024001,1b,0.5\n")
    (tmp_path / "wide.csv").write_text("student,1a,1b\n2024001,2,1\n")
    assert load_instructor_marks(tmp_path / "long.csv") == load_instructor_marks(tmp_path / "wide.csv") \
        == {"2024001": {"1a": 2.0, "1b": 1.0}}


def test_errors_totals_and_risk_levels():
    inst = {"2024001": {"1a": 2.0, "1b": 2.0}, "2024002": {"1a": 1.0, "1b": 0.0}}
    results = [_res("Ali 2024001", [_q("1a", 2.0), _q("1b", 1.0)]),            # 1b wrong by 1, deduction: medium
               _res("x", [_q("1a", 1.0), _q("1b", 0.0, text="")], roll="2024002")]  # exact; 1b flagged missing: high
    flags = [Flag(student_id="x", question_id="1b", kind="missing_answer", detail="d")]
    s, rows = evaluate_run(results, flags, inst)
    assert s["parts"] == 4 and s["mae"] == 0.25 and s["exact"] == 0.75
    assert s["totals_vs_instructor"] == {"S1": [3.0, 4.0], "S2": [1.0, 1.0]}
    assert s["mean_total_error"] == -0.5 and s["total_mae"] == 0.5
    assert s["answers_missing"] == 1 and s["wrong_by_1_or_more"] == 1
    assert s["risk_levels"]["medium"]["wrong"] == 1 and s["wrong_in_high_or_medium"] == "1 of 1"
    assert s["risk_levels"]["high"]["parts"] == 1 and s["risk_levels"]["medium"]["parts"] == 2  # S2 1a: deduction
    assert all("2024" not in json.dumps(r) and "Ali" not in json.dumps(r) for r in rows)


def test_second_opinion_is_scored_and_its_flag_checked_against_wrong_marks():
    """CLAUDE.md rule 2: the trained scorer's comparison is reported. Its flag rule matches the grader's."""
    inst = {"2024001": {"1a": 2.0, "1b": 2.0, "1c": 4.0}}
    qs = [_q("1a", 2.0), _q("1b", 0.0), _q("1c", 4.0, max_marks=4.0)]
    qs[0].second_opinion, qs[1].second_opinion, qs[2].second_opinion = 0.5, 1.5, 4.0  # 1a: false flag; 1b: caught
    s, rows = evaluate_run([_res("2024001", qs)], [], inst)
    so = s["second_opinion"]
    assert so["parts"] == 3 and so["scorer_mae"] == round((1.5 + 0.5 + 0) / 3, 3)
    assert so["disagreement_flags"] == 2 and so["flags_on_wrong_marks"] == 1 and so["wrong_marks_flagged"] == "1 of 1"
    assert rows[0]["second_opinion"] == 0.5
    assert evaluate_run([_res("2024001", [_q("1a", 2.0)])], [], {"2024001": {"1a": 2.0}})[0]["second_opinion"] is None


def test_split_student_is_recombined_and_unknown_results_counted():
    inst = {"2024001": {"1a": 2.0, "1b": 2.0}}
    results = [_res("first half", [_q("1a", 2.0), _q("1b", 0.0, text="")], files=["2024001.pdf"]),
               _res("second half", [_q("1a", 0.0, text=""), _q("1b", 2.0)], files=["2024001.pdf"]),
               _res("stranger", [_q("1a", 2.0)], files=["other.pdf"])]
    s, _ = evaluate_run(results, [], inst)
    assert s["mae"] == 0.0 and s["students_split"] == 1 and s["results_without_instructor_marks"] == 1


def test_longest_key_wins_and_missing_student_counts_as_zero():
    inst = {"2023101": {"1a": 1.0}, "20231011": {"1a": 1.0}}
    s, _ = evaluate_run([_res("s", [_q("1a", 1.0)], files=["20231011.pdf"])], [], inst)
    assert s["students_not_found"] == 1 and s["totals_vs_instructor"] == {"S1": [0.0, 1.0], "S2": [1.0, 1.0]}


def test_results_file_round_trip(tmp_path):
    res = _res("2024001", [_q("1a", 1.5)])
    (tmp_path / "results.json").write_text(json.dumps({"meta": {"model": "m", "seconds": 3},
                                                       "results": [res.model_dump()], "flags": []}))
    (tmp_path / "marks.csv").write_text("student,1a\n2024001,2\n")
    s, rows = evaluate_results_file(tmp_path / "results.json", tmp_path / "marks.csv")
    assert s["mae"] == 0.5 and s["run"] == {"model": "m", "seconds": 3} and rows[0]["risk"] == "medium"
