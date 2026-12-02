"""Tests for dataset schema validation and source loaders."""

import pandas as pd
import pytest

from gradeai.data.schema import validate
from gradeai.data.sources import load_mohler, load_saf
from gradeai.utils.paths import DATA_DIR


def test_validate_rejects_out_of_range_marks():
    df = pd.DataFrame(
        [
            {
                "example_id": "src:q1:s1:C1",
                "source": "synthetic",
                "is_synthetic": True,
                "assignment_id": "a1",
                "question_id": "q1",
                "student_id": "s1",
                "question_text": "What is a stack?",
                "answer_type": "theory",
                "rubric_criterion_id": "C1",
                "rubric_criterion": "Definition",
                "max_marks": 2.0,
                "answer_text": "LIFO data structure.",
                "human_marks": 3.0,
                "score_level": 4,
            }
        ]
    )
    with pytest.raises(ValueError, match="human_marks"):
        validate(df)


@pytest.mark.skipif(
    not (DATA_DIR / "raw" / "saf" / "train.parquet").exists(),
    reason="raw SAF parquet files not downloaded",
)
def test_saf_and_mohler_loaders_no_question_leakage():
    saf_in, saf_sh = load_saf()
    moh_in, moh_sh = load_mohler()
    in_df = pd.concat([saf_in, moh_in], ignore_index=True)
    sh_df = pd.concat([saf_sh, moh_sh], ignore_index=True)
    validate(in_df)
    validate(sh_df)
    assert not (set(in_df["question_id"]) & set(sh_df["question_id"]))
    assert not (set(in_df["question_text"].str.lower()) & set(sh_df["question_text"].str.lower()))
