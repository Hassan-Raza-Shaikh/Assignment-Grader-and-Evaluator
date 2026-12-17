"""Tests for the VLM marking pipeline (D9) that need no model: the VLM call is replaced by a fake."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from gradeai.marking import grader, llm
from gradeai.marking.consistency import near_duplicate_flags
from gradeai.marking.export import write_workbook
from gradeai.marking.ingest import find_submissions, render_submission
from gradeai.marking.rubric import _fix_marks
from gradeai.marking.schemas import (Criterion, CriterionMark, PageAnswer, PageTranscription, Question,
                                     QuestionGrade, Rubric)


def _img(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (300, 400), "white").save(path)


def _rubric() -> Rubric:
    return Rubric(approved=True, questions=[
        Question(id="1", text="Define a stack.", max_marks=4, model_answer="LIFO structure",
                 criteria=[Criterion(id="C1", description="Says LIFO", marks=2),
                           Criterion(id="C2", description="Gives push/pop", marks=2)]),
        Question(id="2", text="Factor x^2-1.", max_marks=2,
                 criteria=[Criterion(id="C1", description="(x-1)(x+1)", marks=2)]),
    ])


def test_find_submissions_groups_nested_folders(tmp_path):
    _img(tmp_path / "sectionA" / "ali" / "p2.jpg")
    _img(tmp_path / "sectionA" / "ali" / "p10.jpg")
    _img(tmp_path / "sectionB" / "sara" / "page1.png")
    _img(tmp_path / "sectionB" / "ali" / "p1.jpg")     # same name, different folder
    (tmp_path / ".hidden").mkdir()
    _img(tmp_path / ".hidden" / "x.png")
    subs = {s.student_id: s for s in find_submissions(tmp_path)}
    assert set(subs) == {"ali", "ali_2", "sara"}
    first_ali = next(s for s in subs.values() if s.files[0].parent.parent.name == "sectionA")
    assert [f.name for f in first_ali.files] == ["p2.jpg", "p10.jpg"]  # natural page order
    render_submission(first_ali, tmp_path / "cache")
    assert len(first_ali.pages) == 2 and all(p.suffix == ".png" for p in first_ali.pages)


def test_fix_marks_scales_criteria_to_printed_max():
    r = _fix_marks(Rubric(questions=[Question(id="1", text="q", max_marks=6,
                                              criteria=[Criterion(id="C1", description="a", marks=1),
                                                        Criterion(id="C2", description="b", marks=2)])]))
    assert [c.marks for c in r.questions[0].criteria] == [2.0, 4.0]
    assert r.approved is False


def test_grade_submission_caps_marks_and_flags(monkeypatch, tmp_path):
    page = tmp_path / "p1.png"
    _img(page)

    def fake_ask(prompt, schema, **kw):
        if schema is PageTranscription:
            return PageTranscription(student_name="Ali", answers=[PageAnswer(question_id="1", text="LIFO, push and pop"),
                                                                  PageAnswer(question_id="9", text="stray text")])
        return QuestionGrade(question_id="x", confidence="high", criteria=[
            CriterionMark(criterion_id="C1", awarded=7.3, reason="r", evidence="LIFO")])  # over the cap, C2 missing

    monkeypatch.setattr(grader, "ask", fake_ask)
    sub = find_submissions(tmp_path)[0]
    sub.pages = [page]
    res, flags = grader.grade_submission(sub, _rubric(), cache_dir=tmp_path / "cache")
    q1 = res.questions[0]
    assert q1.criteria[0].awarded == 2.0           # capped at criterion marks
    assert q1.criteria[1].awarded == 0.0 and q1.confidence == "low"   # missing criterion filled in
    kinds = {f.kind for f in flags}
    assert {"unmapped_text", "missing_answer", "low_confidence"} <= kinds
    assert res.student_name == "Ali"


def test_workbook_and_near_duplicates(tmp_path):
    from gradeai.marking.schemas import GradedQuestion, StudentResult
    rub = _rubric()
    def student(sid, marks):
        return StudentResult(student_id=sid, source_files=[], pages=1, model="fake", questions=[
            GradedQuestion(question_id="1", max_marks=4, awarded=marks, answer_text="A stack is LIFO; push and pop at top.",
                           criteria=[CriterionMark(criterion_id="C1", awarded=marks, reason="why")]),
            GradedQuestion(question_id="2", max_marks=2, awarded=0, answer_text="", criteria=[
                CriterionMark(criterion_id="C1", awarded=0, reason="blank")])])
    results = [student("s1", 4.0), student("s2", 1.0)]
    flags = near_duplicate_flags(results, rub)
    assert {f.student_id for f in flags} == {"s1", "s2"}
    path = write_workbook(results, flags, rub, tmp_path / "marks.xlsx")
    sheets = pd.read_excel(path, sheet_name=None)
    assert set(sheets) == {"Marks", "Deductions", "Answers", "Flags", "Rubric"}
    assert sheets["Marks"]["Total"].tolist() == [4.0, 1.0]
    assert "Lost" in sheets["Deductions"].columns


def test_workbook_drops_control_characters(tmp_path):
    """D16: a reading with a terminal colour code made openpyxl refuse to save the whole workbook."""
    from gradeai.marking.schemas import GradedQuestion, StudentResult
    res = StudentResult(student_id="s1", source_files=[], pages=1, model="fake", questions=[
        GradedQuestion(question_id="1", max_marks=4, awarded=2, answer_text="Var(X) = E[(X - E[X])^2] = \x1b[1m\x1b[0m",
                       criteria=[CriterionMark(criterion_id="C1", awarded=2, reason="ok")])])
    sheets = pd.read_excel(write_workbook([res], [], _rubric(), tmp_path / "m.xlsx"), sheet_name=None)
    assert "\x1b" not in " ".join(sheets["Answers"].astype(str).to_numpy().ravel())


def test_llm_refuses_non_local_endpoint(monkeypatch):
    monkeypatch.setattr(llm, "OLLAMA_URL", "https://api.example.com")
    with pytest.raises(llm.LLMError):
        llm.ask("hi", Rubric)


def test_rubric_table_round_trip_and_validation():
    from gradeai.marking.rubric import rows_to_rubric, rubric_to_rows
    rows = rubric_to_rows(_rubric())
    back, problems = rows_to_rubric(rows)
    assert problems == [] and back.total_marks == 6
    rows[0]["criterion_marks"] = 3   # now Q1 criteria add to 5, not 4
    _, problems = rows_to_rubric(rows)
    assert any("Question 1" in p for p in problems)


def test_question_labels_are_matched_loosely():
    from gradeai.marking.grader import match_question
    r = Rubric(questions=[Question(id=i, text="t", max_marks=1, criteria=[Criterion(id="C1", description="d", marks=1)])
                          for i in ["1", "2a", "3(ii)"]])
    assert match_question("Q1)", r) == "1"
    assert match_question("Question 2 (a).", r) == "2a"
    assert match_question("3ii", r) == "3(ii)"
    assert match_question("unknown", r) is None and match_question("4", r) is None


def test_bare_part_labels_use_the_problem_heading():
    """Real scripts: 'Problem 2' heading, then 'a) ...', 'b)'; the model copied the bare labels (D12)."""
    from gradeai.marking.grader import assign_answer, match_question
    r = Rubric(questions=[Question(id=i, text="t", max_marks=1, criteria=[Criterion(id="C1", description="d", marks=1)])
                          for i in ["1b", "1e", "2a", "2b", "2c"]])
    assert match_question("Problem 2 (b)", r) == "2b"
    ids, ctx = assign_answer("Problem 2:-", "a) r_p(z) = z_p^2 / S", r, "1e")
    assert ids == ["2a"]
    ids, ctx = assign_answer("b)", "dz/dz = ...", r, ctx)
    assert ids == ["2b"] and assign_answer("c)", "S = ...", r, ctx)[0] == ["2c"]
    assert assign_answer("b)", "x", r, "")[0] == []  # no problem known yet: flagged, not guessed
    # A heading with no part labels: every part gets the text (the caller flags it).
    assert assign_answer("Problem 2", "working without labels", r, "1e") == (["2a", "2b", "2c"], "2")
    assert assign_answer("1b", "x", r, "2a")[0] == ["2b"]  # model put the wrong number on 'b)'
    assert assign_answer("1e", "x", r, "2a")[0] == ["1e"]  # no 2e: keep what the model said


def test_whole_page_under_one_label_is_split():
    from gradeai.marking.grader import CONTINUED, split_labelled
    text = "end of 1e\n\nProblem 2:-\na) first part\nb) second part"
    assert split_labelled("1e", text) == [("1e", "end of 1e"), ("Problem 2:-", ""),
                                          ("2a", "a) first part"), ("2b", "b) second part")]
    # Label '3a' on text that first finishes the previous question: that part is a continuation.
    pieces = split_labelled("3a", "(3,3) = 2/9\nProblem 3:-\na) u1 = t^2")
    assert pieces[0] == (CONTINUED, "(3,3) = 2/9") and pieces[-1] == ("3a", "a) u1 = t^2")


def test_bare_parts_take_the_problem_from_the_model_label():
    """Real batch: label '4a' on '<setup> a) ... b) ...' after a page of 3e was filed under 3a, 3b (D12)."""
    from gradeai.marking.grader import assign_answer, split_labelled
    r = Rubric(questions=[Question(id=i, text="t", max_marks=1, criteria=[Criterion(id="C1", description="d", marks=1)])
                          for i in ["1a", "3a", "3b", "3e", "4a", "4b"]])
    pieces = split_labelled("4a", "T_1 = [2 0 -1]\na) indices\nb) y = T_2 v")
    got, ctx = [], "3e"
    for lab, txt in pieces:
        ids, ctx = assign_answer(lab, txt, r, ctx)
        got.append(ids)
    assert got == [["4a"], ["4a"], ["4b"]]  # the setup is problem 4's, not a continuation of 3e
    # The same shape on the first page of a script (no context yet) is not dropped.
    lab, txt = split_labelled("1a", "c = (4,-1,7,2)^T\na) e^3 = ...")[0]
    assert assign_answer(lab, txt, r, "")[0] == ["1a"]
    # The student's written part label beats the model's: '3d' on 'c) ... d) ...' is 3c, then 3d.
    assert [lab for lab, _ in split_labelled("3d", "c) dw/dt = sum\nd) u = Bx")] == ["3c", "3d"]
    # Within the same problem it is a continuation of the part before.
    assert assign_answer(split_labelled("4b", "rest of 4a\nb) y")[0][0], "rest of 4a", r, "4a")[0] == ["4a"]


def test_roll_number_labels_do_not_split_a_script():
    from gradeai.marking.grader import clean_roll, same_student
    assert clean_roll("Reg # 2023999") == clean_roll("Reg#2023999") == clean_roll("Roll No: 2023999") == "2023999"
    assert clean_roll("2023-115") == "2023-115"
    assert same_student(("Sara Ahmed", "2023999"), ("", clean_roll("Reg # 2023999"))) is True


def test_schema_sent_to_the_model_requires_every_field_in_order():
    """Optional fields let qwen3-vl skip `answers` and loop in `notes` until the token cap (D12)."""
    from gradeai.marking.llm import strict_schema
    from gradeai.marking.schemas import PageTranscription
    s = strict_schema(PageTranscription)
    assert s["required"] == ["student_name", "roll_number", "continuation", "answers", "notes"]
    assert s["properties"]["notes"]["maxLength"] == 300
    assert s["$defs"]["PageAnswer"]["required"] == ["question_id", "text", "legible"]
    assert PageTranscription.model_validate({}).answers == []  # replies are still validated with defaults


def test_identity_recovered_from_notes():
    from gradeai.marking.grader import identity_from_notes
    assert identity_from_notes("The student's name is Zain Ali and their roll number is 2023-115.") == ("Zain Ali", "2023-115")
    assert identity_from_notes("") == ("", "")


def test_consistency_keeps_only_real_changes():
    from gradeai.marking.consistency import keep_issue
    assert not keep_issue(2.0, 2.0, 4)   # "consistent" listed as an issue: dropped
    assert not keep_issue(2.25, 2.0, 4)  # rounding-size nudge: dropped
    assert keep_issue(4.0, 2.0, 4)
    assert keep_issue(0.0, 1.0, 2)



def test_split_by_identity_handles_stacks_and_misreads():
    from pathlib import Path

    from gradeai.marking.grader import same_student, split_by_identity
    from gradeai.marking.ingest import Submission
    from gradeai.marking.schemas import PageTranscription

    def page(name="", roll=""):
        return PageTranscription(student_name=name, roll_number=roll, answers=[], notes="")

    assert same_student(("Sara Ahmed", "2023-077"), ("Sara Ahmad", "2023-071"))  # misread both a little
    assert same_student(("Sara Ahmed", ""), ("", "2023-077")) is None             # cannot compare: no split
    assert same_student(("Hina Malik", "2023-201"), ("Omar Farooq", "2023-202")) is False

    trs = [page("Hina Malik", "2023-201"), page(), page("Omar Farooq", "2023-202"), page(),
           page("Omar Farooq"), None]
    sub = Submission("stack", [Path("stack.pdf")], pages=[Path(f"p{i}.png") for i in range(6)])
    parts = split_by_identity(sub, trs)
    assert [p.student_id for p, _ in parts] == ["stack_p1", "stack_p3"]
    assert [len(p.pages) for p, _ in parts] == [2, 4] and "pages 3-6" in parts[1][0].note
    single = split_by_identity(sub, [page("Ali", "1"), page(), page("Ali", "1")] + [page()] * 3)
    assert len(single) == 1 and single[0][0] is sub


def test_feedback_pdfs_use_final_reason(tmp_path):
    import zipfile

    import pymupdf

    from gradeai.marking.feedback import student_reason, write_feedback_zip
    from gradeai.marking.schemas import CriterionMark, GradedQuestion, StudentResult

    assert student_reason("Old: 1 is fair. [Changed by Dr X to 2: Both uses are valid.]") == \
        "Marked by Dr X: Both uses are valid."
    rub = _rubric()
    q = rub.questions[0]
    res = [StudentResult(student_id=s, student_name="Same Name", roll_number="", source_files=[], pages=1, model="m",
                         questions=[GradedQuestion(question_id=q.id, max_marks=q.max_marks, awarded=1.0, answer_text="a",
                                                   criteria=[CriterionMark(criterion_id=c.id, awarded=0.5, reason="why",
                                                                           evidence="quote") for c in q.criteria])])
           for s in ("a", "b")]
    z = write_feedback_zip(res, rub, tmp_path)
    names = zipfile.ZipFile(z).namelist()
    assert len(names) == 2 and len(set(names)) == 2  # same name must not overwrite
    text = pymupdf.open(tmp_path / "feedback" / names[0])[0].get_text()
    assert "why" in text and "quote" in text


def test_continuation_joins_previous_question(monkeypatch, tmp_path):
    from pathlib import Path

    from gradeai.marking.ingest import Submission

    seen = {}

    def fake_ask(prompt, schema, **kw):
        seen[prompt.split("Question ")[1][:1]] = prompt  # remember what each question was marked on
        return QuestionGrade(question_id="x", confidence="high", criteria=[])

    monkeypatch.setattr(grader, "ask", fake_ask)
    trs = [PageTranscription(continuation="orphan at top", answers=[PageAnswer(question_id="Q1)", text="LIFO")]),
           PageTranscription(continuation="push and pop", answers=[PageAnswer(question_id="2", text="(x-1)(x+1)")])]
    sub = Submission("s", [Path("s.pdf")], pages=[Path("a.png"), Path("b.png")])
    res, flags = grader.grade_transcribed(sub, trs, _rubric())
    assert res.questions[0].answer_text == "LIFO\npush and pop"     # page-2 top text joins Q1
    assert any(f.kind == "unmapped_text" and "orphan" in f.detail for f in flags)  # nothing before page 1 to join
    assert res.page_images == ["a.png", "b.png"]
    assert res.questions[0].pages == [1, 2] and res.questions[1].pages == [2]  # Review jumps to these pages


def test_identity_from_notes_ignores_negative_phrasing():
    assert grader.identity_from_notes("The student's name and roll number are not present on this page.") == ("", "")
    assert grader.identity_from_notes("Name: Not visible. Roll No: illegible") == ("", "")
    assert grader.identity_from_notes("roll no: 21-CS-104, name: Sara Ahmed") == ("Sara Ahmed", "21-CS-104")



def test_unread_page_marks_student_incomplete(monkeypatch, tmp_path):
    from pathlib import Path

    import openpyxl

    from gradeai.marking.export import write_workbook
    from gradeai.marking.feedback import write_feedback_zip
    from gradeai.marking.ingest import Submission

    monkeypatch.setattr(grader, "ask", lambda *a, **k: QuestionGrade(question_id="x", confidence="high", criteria=[]))
    sub = Submission("s", [Path("s.pdf")], pages=[Path("a.png"), Path("b.png")])
    res, flags = grader.grade_transcribed(sub, [PageTranscription(student_name="Ali"), None], _rubric())
    assert res.unread_pages == [2] and not res.complete
    assert any(f.kind == "llm_error" and "INCOMPLETE" in f.detail for f in flags)
    wb = openpyxl.load_workbook(write_workbook([res], flags, _rubric(), tmp_path / "m.xlsx"))
    header = [c.value for c in wb["Marks"][1]]
    assert wb["Marks"][2][header.index("Status")].value.startswith("INCOMPLETE")
    write_feedback_zip([res], _rubric(), tmp_path)
    assert not list((tmp_path / "feedback").glob("*.pdf"))   # no feedback for unfinished marks


def test_fix_marks_normalises_labels_and_criterion_ids():
    r = _fix_marks(Rubric(questions=[Question(id=x, text="t", max_marks=2,
                                              criteria=[Criterion(id="Q1a", description="d", marks=2)])
                                     for x in ["Q1", "Question 2a", "q.3", "2b", "Quiz"]]))
    assert [q.id for q in r.questions] == ["1", "2a", "3", "2b", "Quiz"]
    assert {q.criteria[0].id for q in r.questions} == {"C1"}



def test_empty_part_is_marked_against_its_whole_problem():
    """Real batch: 'c)' read as '(2)' left 5c empty though its working was under 5b (D12)."""
    from gradeai.marking.grader import whole_problem_texts
    r = Rubric(questions=[Question(id=i, text="t", max_marks=1, criteria=[Criterion(id="C1", description="d", marks=1)])
                          for i in ["4a", "5a", "5b", "5c"]])
    texts = {"5a": ["heading text", "a) depends"], "5b": ["heading text", "b) chain (2) stacked"], "4a": ["x"]}
    assert whole_problem_texts(texts, r) == {"4": "x", "5": "heading text\na) depends\nb) chain (2) stacked"}
    assert "6" not in whole_problem_texts(texts, r)  # a problem with no text stays a plain missing answer


def test_cut_page_is_read_again_in_halves(tmp_path, monkeypatch):
    """Real batch: 11 of 59 pages were cut short by a repetition loop (D12)."""
    from PIL import Image, ImageDraw
    from gradeai.marking import grader
    from gradeai.marking.llm import CUT_NOTE
    from gradeai.marking.schemas import PageAnswer, PageTranscription
    page = tmp_path / "abc_p001.png"
    im = Image.new("RGB", (200, 400), "white")
    d = ImageDraw.Draw(im)
    for y in list(range(20, 170, 10)) + list(range(240, 390, 10)):  # writing, with a gap around 170-240
        d.line((10, y, 190, y), fill="black", width=3)
    im.save(page)
    calls = []

    def fake(path, rubric, page_no, prev_qid, model=None, cache_dir=None, stage=""):
        calls.append((path.name, str(page_no), prev_qid))
        if "half" not in str(page_no):
            return PageTranscription(answers=[PageAnswer(question_id="1a", text="a) x = 1 x = 1")], notes=CUT_NOTE)
        if "top" in str(page_no):
            return PageTranscription(answers=[PageAnswer(question_id="1a", text="a) x = 1")])
        return PageTranscription(continuation="so x = 1", answers=[PageAnswer(question_id="1b", text="b) y = 2")])

    monkeypatch.setattr(grader, "transcribe_page", fake)
    r = Rubric(questions=[Question(id=i, text="t", max_marks=1, criteria=[Criterion(id="C1", description="d", marks=1)])
                          for i in ["1a", "1b"]])
    tr = grader.read_page(page, r, 1, "")
    assert [c[1] for c in calls] == ["1", "1 (top half)", "1 (bottom half)"]
    assert calls[2][2] == "1a"  # the bottom half knows the question the top half ended on
    assert [(a.question_id, a.text) for a in tr.answers] == [("1a", "a) x = 1\nso x = 1"), ("1b", "b) y = 2")]
    top, bottom = grader.split_page(page)
    assert top.parent.name == "halves" and not list(tmp_path.glob("abc_p*_top.png"))
    assert 170 <= Image.open(top).height <= 240  # cut in the gap, not through the writing


def test_risk_levels_follow_what_predicted_wrong_marks():
    """Real batch (D12): missing/low-confidence parts were often wrong; trained-scorer disagreement alone was not."""
    from gradeai.marking.risk import part_risk
    assert part_risk({"missing_answer"}) == part_risk({"low_confidence", "illegible"}) == "high"
    assert part_risk({"illegible"}) == "medium"
    assert part_risk({"model_disagreement"}) == "low" and part_risk(set()) == "none"
    assert part_risk(set(), 2, 4) == "medium" and part_risk(set(), 4, 4) == "none"  # deductions get checked
    assert part_risk(set(), 0, 4) == "high" and part_risk(set(), 0, 4, answered=False) == "medium"


def test_lines_repeated_by_a_loop_are_dropped_and_flagged():
    from gradeai.marking.grader import drop_repeated_lines
    loop = "partial w / partial x_2 = 4*u_1 + 3"
    tr = PageTranscription(answers=[PageAnswer(question_id="3d", text="\n".join(["u_1 = 1", loop, loop, loop, loop, "= 7", "= 7", "= 7"]))])
    out = drop_repeated_lines(tr).answers[0]
    assert out.text.split("\n") == ["u_1 = 1", loop, loop, "= 7", "= 7", "= 7"]  # short lines may repeat
    assert out.legible is False


def test_parallel_marking_gives_the_same_result_in_rubric_order(monkeypatch):
    """GRADE_WORKERS only changes speed: same marks, flags and order as marking one part at a time."""
    import random
    import time
    from pathlib import Path

    from gradeai.marking.ingest import Submission
    from gradeai.marking.llm import LLMError

    def fake_ask(prompt, schema, **kw):
        time.sleep(random.random() / 50)  # finish out of order
        if "Question 2" in prompt:
            raise LLMError("model fell over")
        return QuestionGrade(question_id="x", confidence="high", criteria=[])

    monkeypatch.setattr(grader, "ask", fake_ask)
    trs = [PageTranscription(answers=[PageAnswer(question_id="1", text="LIFO"), PageAnswer(question_id="2", text="x")])]
    sub = Submission("s", [Path("s.pdf")], pages=[Path("a.png")])
    out = []
    for workers in (1, 4):
        monkeypatch.setattr(grader, "GRADE_WORKERS", workers)
        res, flags = grader.grade_transcribed(sub, trs, _rubric())
        out.append((res.model_dump(), [f.model_dump() for f in flags]))
    assert out[0] == out[1]
    assert [q["question_id"] for q in out[0][0]["questions"]] == [q.id for q in _rubric().questions]
    assert any(f["kind"] == "llm_error" and f["question_id"] == _rubric().questions[1].id for f in out[0][1])


def test_reading_that_copies_the_question_is_caught():
    q = "u_1 = t^2, u_2 = sin t, w = u_1 u_2. Write dw/dt via the chain rule over u_1 and u_2."
    assert grader.echoes_question("u_1 = t^2, u_2 = sin t, w = u_1 u_2. Write dw/dt via the chain rule over u_1 and u_2.", q)
    assert not grader.echoes_question("a) u1 = t^2, u2 = sint, w = u1 u2\ndw/dt = (sint)(2t) + (t^2)(cost)", q)
    assert not grader.echoes_question("dw/dt", q)  # too short to judge


def test_same_roll_number_under_another_label_does_not_split_a_script():
    """D13: one page's roll came back as 'Key # 2023999' and the script was split into three students."""
    from pathlib import Path

    from gradeai.marking.grader import clean_roll, same_student, split_by_identity
    from gradeai.marking.ingest import Submission
    from gradeai.marking.schemas import PageTranscription

    assert clean_roll("Key # 2023999") == "2023999" and clean_roll("Reg # 2023999") == "2023999"
    assert clean_roll("2023-CS-17") == "2023-CS-17"  # roll numbers with letters are left alone
    assert same_student(("Sara Ahmed", "2023999"), ("Key", "Key # 2023999"))
    trs = [PageTranscription(student_name="Sara Ahmed", roll_number="2023999"),
           PageTranscription(student_name="Key", roll_number="Key # 2023999"),
           PageTranscription(roll_number="2023999")]
    sub = Submission("s", [Path("s.pdf")], pages=[Path(f"p{i}.png") for i in range(3)])
    assert len(split_by_identity(sub, trs)) == 1


def test_dotted_item_numbers_are_matched_and_split():
    """AI341 Assignment 2 numbers its items 1.1, 1.2 (a), 2.3; ... (D14). Sub-part labels fall under the item
    when the rubric marks the item as a whole, and only lines starting with a rubric item number are cut."""
    from gradeai.marking.grader import assign_answer, dotted_items, match_question, split_labelled
    from gradeai.marking.schemas import Criterion, Question, Rubric

    r = Rubric(questions=[Question(id=i, text="t", max_marks=1, criteria=[Criterion(id="C1", description="d", marks=1)])
                          for i in ["1.1", "1.2", "1.3", "2.1", "2.2", "4.3"]])
    assert [match_question(lab, r, ctx) for lab, ctx in [("Q1.1", ""), ("1.2 (a)", ""), ("(b)", "1.2"), ("2.2;", ""),
                                                         ("4.3(c)", ""), ("1-3", "")]] == ["1.1", "1.2", "1.2", "2.2", "4.3", "1.3"]
    text = "P(1)=1/6, sum 1\n1.2\n(a) 0.7x0.7 = 0.49\n(b) 0.21\n1.3 independent: P(AB)=P(A)P(B)\n2.1 = 0.2+1.0\nQ2.2; Var = 0.49"
    ctx, got = "", []
    for lab, txt in split_labelled("1.1", text, dotted_items(r)):
        qids, ctx = assign_answer(lab, txt, r, ctx)
        got.append((qids, txt.strip()))
    assert [q for q, t in got if t] == [["1.1"], ["1.2"], ["1.2"], ["1.3"], ["2.2"]]
    assert "2.1 = 0.2+1.0" in got[-2][1]  # a calculation line is not a label
    assert dotted_items(_rubric()) == frozenset()  # papers numbered 1, 2a, ... are not affected


def test_long_paper_draft_keeps_answerable_parts_and_room_to_reply(monkeypatch, tmp_path):
    """Per-page drafting (papers over 4 pages) must ask for long replies and drop zero-mark headings (D14)."""
    from gradeai.marking import rubric as rub
    from gradeai.marking.schemas import Criterion, Question, Rubric

    calls = []
    def fake_ask(prompt, schema, model=None, images=None, system="", max_tokens=2048, num_ctx=16384):
        calls.append(max_tokens)
        page = len(calls)
        qs = [Question(id=f"{page}.1", text="Compute it.", max_marks=2,
                       criteria=[Criterion(id="C1", description="right", marks=2)]),
              Question(id=f"Part {page}", text="Heading", max_marks=0, criteria=[])]
        return Rubric(title="Synthetic paper" if page == 2 else "", questions=qs)
    monkeypatch.setattr(rub, "ask", fake_ask)
    pages = [tmp_path / f"p{i}.png" for i in range(5)]
    r = rub.draft_rubric(pages)
    assert [q.id for q in r.questions] == ["1.1", "2.1", "3.1", "4.1", "5.1"]
    assert r.title == "Synthetic paper"
    assert min(calls) >= 6000 and not r.approved


def test_long_paper_draft_asks_again_for_numbered_items_it_skipped(monkeypatch, tmp_path):
    """D14: the per-page draft of the real A2 paper had 6.1 and 6.4 but not 6.2 and 6.3. The pages beside the
    gap are asked for each one on its own; only that item is taken, and the items go in number order."""
    from gradeai.marking import rubric as rub
    from gradeai.marking.schemas import Criterion, Question, Rubric

    def q(i):
        return Question(id=i, text=f"Part {i}", max_marks=2, criteria=[Criterion(id="C1", description="d", marks=2)])
    first = {0: ["5.1"], 1: ["6.1"], 2: ["6.4", "6.5"], 3: ["7.1"], 4: ["7.2"]}
    prompts = []
    def fake_ask(prompt, schema, images=None, **kw):
        prompts.append(prompt)
        page = int(images[0].stem[1:])
        if "Only these items are wanted" in prompt:
            item = prompt.split("Only these items are wanted from this page: ")[1].split(" ")[0]
            return Rubric(questions=[q(item), q("6.4"), q("9.9")] if page == 1 else [])
        return Rubric(questions=[q(i) for i in first[page]])
    monkeypatch.setattr(rub, "ask", fake_ask)
    r = rub.draft_rubric([tmp_path / f"p{i}.png" for i in range(5)])
    assert [x.id for x in r.questions] == ["5.1", "6.1", "6.2", "6.3", "6.4", "6.5", "7.1", "7.2"]
    asked = [p.split("wanted from this page: ")[1][:3] for p in prompts if "wanted from this page" in p]
    assert asked == ["6.2", "6.3"]  # one item per call; found on the page before the gap, so no second page
    assert rub._gap_pages({"1.1": 0, "1.2": 0}) == {}  # a paper that simply ends has no gap


def test_copied_question_on_a_later_page_is_left_out_of_a_real_answer(monkeypatch):
    """D14: a page holding only a printed plot came back as the question texts; they must not be appended
    to the real answers read from earlier pages."""
    from pathlib import Path

    from gradeai.marking.ingest import Submission

    seen = {}
    def fake_ask(prompt, schema, **kw):
        seen[prompt.split("Question ")[1].split(" ")[0]] = prompt
        return QuestionGrade(question_id="x", confidence="high", criteria=[])

    monkeypatch.setattr(grader, "ask", fake_ask)
    long_q = "Explain what a stack is and give its two basic operations with an everyday example."
    rubric = _rubric()
    rubric.questions[0].text = long_q
    trs = [PageTranscription(answers=[PageAnswer(question_id="1", text="A stack is LIFO: push and pop, like plates.")]),
           PageTranscription(answers=[PageAnswer(question_id="1", text="1: " + long_q)])]
    sub = Submission("s", [Path("s.pdf")], pages=[Path("a.png"), Path("b.png")])
    res, flags = grader.grade_transcribed(sub, trs, rubric)
    assert res.questions[0].answer_text == "A stack is LIFO: push and pop, like plates."
    assert any(f.kind == "illegible" and f.question_id == "1" and "Page 2" in f.detail for f in flags)
    rubric.questions[1].text = "Factor the polynomial x^2 - 1 completely over the integers and check it."
    trs[1].answers.append(PageAnswer(question_id="2", text=rubric.questions[1].text))
    res, flags = grader.grade_transcribed(sub, trs, rubric)
    page2 = [f for f in flags if "Page 2" in f.detail]
    assert len(page2) == 1 and "1, 2" in page2[0].detail  # one flag per page, not one per part


def test_own_item_number_at_start_wins_and_list_markers_continue(monkeypatch):
    """D14 (real A2): 'Part 5: ...' label on '5.1: ...' text, top-of-page text starting '5.3: ...', and table
    rows labelled with circled numbers must reach 5.1, 5.3 and 7.4 instead of being dropped or misfiled."""
    from pathlib import Path

    from gradeai.marking.ingest import Submission

    monkeypatch.setattr(grader, "ask", lambda *a, **k: QuestionGrade(question_id="x", confidence="high", criteria=[]))
    ids = ["5.1", "5.2", "5.3", "7.4"]
    rubric = Rubric(approved=True, questions=[Question(id=i, text=f"Question {i}", max_marks=2,
                                                       criteria=[Criterion(id="C1", description="d", marks=2)]) for i in ids])
    trs = [PageTranscription(answers=[PageAnswer(question_id="Part 5: Gaussian noise", text="5.1: 2, 4, 9\n(a) L = product"),
                                      PageAnswer(question_id="5.2", text="y ~ N(wx+b, s^2)")]),
           PageTranscription(continuation="5.3: MSE comes from Gaussian noise",
                             answers=[PageAnswer(question_id="7.4", text="① Gaussian | Bernoulli"),
                                      PageAnswer(question_id="②", text="Loss name: MSE | cross-entropy")])]
    sub = Submission("s", [Path("s.pdf")], pages=[Path("a.png"), Path("b.png")])
    res, _ = grader.grade_transcribed(sub, trs, rubric)
    got = {q.question_id: q.answer_text for q in res.questions}
    assert got["5.1"].startswith("2, 4, 9") and "(a) L = product" in got["5.1"]
    assert got["5.2"] == "y ~ N(wx+b, s^2)"
    assert got["5.3"] == "MSE comes from Gaussian noise"
    assert "Loss name" in got["7.4"] and "Gaussian | Bernoulli" in got["7.4"]
    six = Rubric(approved=True, questions=[Question(id=i, text=f"Question {i}", max_marks=2, criteria=[
        Criterion(id="C1", description="d", marks=2)]) for i in ("6.1", "6.2")])
    trs = [PageTranscription(answers=[PageAnswer(question_id="Problem 6", text="(a) 1 bit\n(b) rare is surprising\n6.2\n(a) H = 1")])]
    res, _ = grader.grade_transcribed(Submission("t", [Path("t.pdf")], pages=[Path("c.png")]), trs, six)
    got = {q.question_id: q.answer_text for q in res.questions}
    assert "1 bit" in got["6.1"] and "rare is surprising" in got["6.1"] and got["6.2"] == "(a) H = 1"
    assert grader.match_question("4.2 2.", six) is None and grader.match_question("6.2 2.", six) == "6.2"
    items = frozenset({"1.2", "1.3"})
    assert grader.split_labelled("1.2", "c) 0.42\n[1.3]\nIndependent: no effect", items) == [
        ("1.2", "c) 0.42"), ("1.3", "Independent: no effect")]
    assert grader.split_labelled("1.2", "c) 0.42\n1.3 = not an item", items) == [("1.2", "c) 0.42\n1.3 = not an item")]


def test_part_skipped_between_answered_parts_is_reread_from_the_top_half(monkeypatch, tmp_path):
    """D14: '7.2' at the top of a page was never read while 7.1 and 7.3 were. Only such gaps are re-read,
    once per page; parts after the student's last answer are not."""
    from gradeai.marking.ingest import Submission

    ids = ["7.1", "7.2", "7.3", "8.1"]
    rubric = Rubric(approved=True, questions=[Question(id=i, text=f"Question {i} text here", max_marks=2,
                                                       criteria=[Criterion(id="C1", description="d", marks=2)]) for i in ids])
    pages = []
    for i in range(2):
        _img(tmp_path / f"p{i}.png")
        pages.append(tmp_path / f"p{i}.png")
    calls = []
    def fake_page(page, rub, page_no, prev_qid, model=None, cache_dir=None, stage=""):
        calls.append(str(page_no))
        if page_no == 1:
            return PageTranscription(answers=[PageAnswer(question_id="7.1", text="binary CE")])
        if page_no == 2:
            return PageTranscription(answers=[PageAnswer(question_id="7.3", text="-log y_c")])
        return PageTranscription(answers=[PageAnswer(question_id="7.2", text="L = prod y_k^y_k"),
                                          PageAnswer(question_id="7.3", text="-log y_c")])
    monkeypatch.setattr(grader, "transcribe_page", fake_page)
    trs, flags = grader.transcribe_submission(Submission("s", pages, pages=pages), rubric)
    assert calls == ["1", "2", "2 (top half)"]  # 8.1 comes after the last answer: no re-read for it
    assert [a.question_id for a in trs[1].answers] == ["7.2", "7.3"]
    assert any(f.question_id == "7.2" and "top half" in f.detail for f in flags)


def test_end_of_a_part_lost_at_a_page_break_is_reread_from_the_next_page_top(monkeypatch, tmp_path):
    """D14: 8.2 asks for (a)-(d); the reading of the next page began at 8.3 and (c)-(d) above it were lost.
    The top half of that page is read again; only new text for 8.2 is kept. A part that reaches its last
    sub-part, or labels none, costs no call."""
    from gradeai.marking.ingest import Submission

    assert grader.missing_sub_parts("(a) x (b) y (c) z (d) w", "(a) 1\n(b) 2") == ["c", "d"]
    assert grader.missing_sub_parts("(a) x (b) y", "a) 1\nb) 2") == []
    assert grader.missing_sub_parts("(a) x (b) y", "no labels at all") == []
    qs = {"8.1": "Compute the loss.", "8.2": "(a) show it (b) show that (c) compute both (d) explain",
          "8.3": "Two reasons not to use MSE."}
    rubric = Rubric(approved=True, questions=[Question(id=i, text=t, max_marks=2,
                                                       criteria=[Criterion(id="C1", description="d", marks=2)]) for i, t in qs.items()])
    pages = []
    for i in range(2):
        _img(tmp_path / f"p{i}.png")
        pages.append(tmp_path / f"p{i}.png")
    calls = []
    def fake_page(page, rub, page_no, prev_qid, model=None, cache_dir=None, stage=""):
        calls.append((str(page_no), prev_qid))
        if page_no == 1:
            return PageTranscription(answers=[PageAnswer(question_id="8.1", text="-ln 0.001 = 6.9"),
                                              PageAnswer(question_id="8.2", text="(a) y_hat - 1\n(b) 2(y-1)y(1-y)")])
        if page_no == 2:
            return PageTranscription(answers=[PageAnswer(question_id="8.3", text="MSE assumes Gaussian noise")])
        return PageTranscription(continuation="(c) -0.9975 and -0.005, about 200 times\n(d) MSE barely learns",
                                 answers=[PageAnswer(question_id="8.3", text="MSE assumes Gaussian noise")])
    monkeypatch.setattr(grader, "transcribe_page", fake_page)
    trs, flags = grader.transcribe_submission(Submission("s", pages, pages=pages), rubric)
    assert calls[2:] == [("2 (top half)", "8.2")]
    assert trs[1].continuation.startswith("(c) -0.9975")
    assert [a.question_id for a in trs[1].answers] == ["8.3"]
    assert any(f.question_id == "8.2" and "(c), (d)" in f.detail for f in flags)


def test_criteria_the_grader_left_out_are_asked_for_once_more(monkeypatch):
    """D14: long answers came back with criteria missing, which scored 0. One retry names them all; only
    the missing ones are taken from it, and a criterion still missing keeps the 'check manually' note."""
    from gradeai.marking.schemas import CriterionMark

    q = Question(id="4.1", text="(a) write L (b) fill the table (c) which p", max_marks=6,
                 criteria=[Criterion(id="C1", description="(a)", marks=2), Criterion(id="C2", description="(b)", marks=3),
                           Criterion(id="C3", description="(c)", marks=1)])
    prompts = []
    def fake_ask(prompt, schema, **k):
        prompts.append(prompt)
        if len(prompts) == 1:
            return QuestionGrade(question_id="4.1", confidence="high",
                                 criteria=[CriterionMark(criterion_id="C1", awarded=2, reason="right")])
        return QuestionGrade(question_id="4.1", confidence="high",
                             criteria=[CriterionMark(criterion_id="C1", awarded=0, reason="changed its mind"),
                                       CriterionMark(criterion_id="C2", awarded=3, reason="table right")])
    monkeypatch.setattr(grader, "ask", fake_ask)
    g = grader.grade_answer(q, "L = p^3 (1-p)^5 ...")
    assert len(prompts) == 2 and "C1, C2, C3" in prompts[1]
    assert [c.awarded for c in g.criteria] == [2, 3, 0]
    assert "check manually" in g.criteria[2].reason and g.confidence == "low"


def test_reread_flags_reach_the_instructor_and_unread_pages_are_not_flagged_twice():
    """D14: the flags from reading were thrown away by every caller, so text added by a re-read was never
    shown for checking. Unread pages are flagged again by marking and must not appear twice."""
    from gradeai.marking.schemas import Flag

    read = [Flag(student_id="file", question_id="8.2", kind="unmapped_text", detail="Page 18: the end of 8.2 ..."),
            Flag(student_id="file", kind="llm_error", detail="Page 3: timeout")]
    kept = grader.reread_flags(read, ["2024999"])
    assert [(f.student_id, f.kind) for f in kept] == [("2024999", "unmapped_text")]
    assert grader.reread_flags(read, []) == []


def test_sideways_scan_is_turned_upright_and_portrait_pages_are_left_alone():
    """D14: a real A2 script was scanned with every page turned a quarter. Synthetic 'writing': dark bars that
    all start at the left margin and end at different lengths, as lines of handwriting do."""
    import random

    from PIL import ImageDraw

    from gradeai.marking.ingest import upright

    random.seed(0)
    page = Image.new("RGB", (600, 850), "white")
    draw = ImageDraw.Draw(page)
    for y in range(60, 800, 40):
        draw.rectangle([50, y, 50 + random.randint(200, 500), y + 12], fill="black")
    for turned in (page.rotate(90, expand=True), page.rotate(270, expand=True)):
        fixed = upright([turned, page])
        assert fixed[0].size == page.size and fixed[1] is page
        a = np.asarray(fixed[0].convert("L"), dtype=float)
        assert np.abs(a - np.asarray(page.convert("L"), dtype=float)).mean() < 1  # turned back, not upside down
    assert upright([page])[0] is page


def test_draft_is_checked_against_a_typed_papers_parts_and_printed_totals(monkeypatch, tmp_path):
    """Real A1 paper (D15): every part drafted at 5 marks though each problem prints its total, and 3(d)-(e),
    on the next page, lost. The paper's text layer says both."""
    from gradeai.marking import rubric as rubric_mod
    texts = ["Cover page\n1. Show every step.\n",
             "Problem 1. Sums\n(20 marks)\n(a) Write I.\n(b) Expand.\nProblem 3. Chain rule\n(20 marks)\n"
             "(a) Let u.\n(b) Add.\n(c) In general.\n",
             "(d) Now let x.\n(e) Add a second stage.\n"]
    outline = rubric_mod.paper_outline(texts)
    assert outline == {"1": {"total": 20.0, "parts": {"a": 1, "b": 1}},
                       "3": {"total": 20.0, "parts": {"a": 1, "b": 1, "c": 1, "d": 2, "e": 2}}}
    assert rubric_mod.paper_outline(["1.1 Explain.\n6.2 Derive.\n"]) == {}  # dotted papers are not checked

    def q(qid, marks=5.0):
        return Question(id=qid, text=f"part {qid}", max_marks=marks,
                        criteria=[Criterion(id="C1", description="right", marks=marks)])
    asked = []

    def fake_ask(prompt, schema, images=None, **_kw):
        asked.append((prompt.split("Only these items are wanted from this page: ")[1].split(" ")[0], images))
        label = asked[-1][0]
        return Rubric(questions=[q("3d", 20.0) if label == "3(d)" else q("3e")])  # alone, it takes the whole 20
    monkeypatch.setattr(rubric_mod, "ask", fake_ask)
    pages = [tmp_path / f"p{i}.png" for i in range(3)]
    draft = Rubric(questions=[q("1a"), q("1b"), q("3a"), q("3b"), q("3c")])
    out = rubric_mod.match_paper(draft, outline, pages, "", "m")
    assert [x.id for x in out.questions] == ["1a", "1b", "3a", "3b", "3c", "3d", "3e"]
    assert [a[0] for a in asked] == ["3(d)", "3(e)"] and asked[0][1] == [pages[1], pages[2]]
    assert sum(x.max_marks for x in out.questions if x.id.startswith("1")) == 20  # was 10
    assert sum(x.max_marks for x in out.questions if x.id.startswith("3")) == 20  # was 25 with 3(d)-(e)
    assert {x.id: x.max_marks for x in out.questions if x.id.startswith("3")} == {
        "3a": 4, "3b": 4, "3c": 4, "3d": 4, "3e": 4}  # the recovered 3(d) does not keep its 20
    assert "Problem 1 prints 20" in out.notes and "3(d) was missed" in out.notes
    fixed = rubric_mod._fix_marks(out)
    assert all(abs(sum(c.marks for c in x.criteria) - x.max_marks) < 1e-6 for x in fixed.questions)
