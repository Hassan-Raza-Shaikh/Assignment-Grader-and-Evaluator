import pandas as pd

from gradeai.data.schema import marks_to_level
from gradeai.data.splits import check_no_group_overlap, group_split


def _toy(n_questions=40, answers_per_q=10):
    rows = [{"question_id": f"q{q}", "student_id": f"s{s}"}
            for q in range(n_questions) for s in range(answers_per_q)]
    return pd.DataFrame(rows)


def test_no_question_in_two_splits():
    df = _toy()
    split = group_split(df, seed=0)
    check_no_group_overlap(df, split)
    assert set(split) == {"train", "val", "test"}


def test_ratios_roughly_respected():
    df = _toy()
    frac = group_split(df, seed=1).value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.06
    assert abs(frac["val"] - 0.15) < 0.06


def test_deterministic():
    df = _toy()
    assert group_split(df, seed=3).equals(group_split(df, seed=3))


def test_marks_to_level():
    assert marks_to_level(0, 4, 5) == 0
    assert marks_to_level(2, 4, 5) == 2
    assert marks_to_level(4, 4, 5) == 4
