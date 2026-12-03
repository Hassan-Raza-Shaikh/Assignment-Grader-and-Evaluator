"""Loader for the Mohler et al. (2011) Computer Science Data Structures ASAG dataset.

Source: nkazi/MohlerASAG (CC-BY-4.0), raw open-ended split (0-5 scale, 2 graders).
Holds out assignments E11 and E12 as unseen exams for the shifted test set, keeping any
repeated question text from E01-E10 out of the shifted set to prevent question leakage.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from gradeai.data.schema import marks_to_level
from gradeai.utils.paths import DATA_DIR

SHIFTED_ASSIGNMENTS = {"E11", "E12"}
MOHLER_MAX_MARKS = 5.0


def _clean_html_text(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace(r"<br\s*/?>", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def load_mohler(raw_dir: Path | None = None, num_levels: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Mohler raw_oe.parquet into (in_dist_df, shifted_df) in the common schema."""
    mohler_path = (raw_dir or DATA_DIR / "raw") / "mohler" / "raw_oe.parquet"
    df = pd.read_parquet(mohler_path)

    parts = df["id"].astype(str).str.split(".", n=2, expand=True)
    asn = parts[0]
    qnum = parts[1]
    sid = parts[2]
    orig_qid = "mohler_" + asn + "." + qnum
    marks = df["score_avg"].astype(float).clip(0.0, MOHLER_MAX_MARKS)

    q_text = _clean_html_text(df["question"])
    ref_text = _clean_html_text(df["instructor_answer"])
    ans_text = _clean_html_text(df["student_answer"])

    # Use one canonical question_id per distinct question_text so repeated exam questions stay in one split.
    q_norm = q_text.str.lower()
    first_qid_by_text = (
        pd.DataFrame({"q_norm": q_norm, "qid": orig_qid})
        .drop_duplicates("q_norm")
        .set_index("q_norm")["qid"]
    )
    qid = q_norm.map(first_qid_by_text)

    converted = pd.DataFrame(
        {
            "example_id": [f"mohler:{q}:{s}:C1" for q, s in zip(orig_qid, sid)],
            "source": "mohler2011",
            "is_synthetic": False,
            "assignment_id": "mohler_" + asn,
            "question_id": qid,
            "student_id": sid,
            "question_text": q_text,
            "answer_type": "theory",
            "rubric_criterion_id": "C1",
            "rubric_criterion": "Correctness and completeness relative to the instructor answer.",
            "reference_answer": ref_text,
            "max_marks": MOHLER_MAX_MARKS,
            "answer_text": ans_text,
            "answer_image_path": None,
            "human_marks": marks,
            "score_level": [marks_to_level(float(m), MOHLER_MAX_MARKS, num_levels) for m in marks],
            "human_feedback": None,
            "page_number": pd.NA,
            "evidence_region": None,
            "annotator_id": "mohler_grader_avg",
            "second_rater_marks": df["score_grader_2"].astype(float),
            "adjudicated": False,
            "rubric_version": "mohler_v1",
        }
    )

    in_dist_questions = set(converted.loc[~asn.isin(SHIFTED_ASSIGNMENTS), "question_text"].str.lower())
    is_shifted = asn.isin(SHIFTED_ASSIGNMENTS) & ~converted["question_text"].str.lower().isin(in_dist_questions)
    in_dist_df = converted[~is_shifted].reset_index(drop=True)
    shifted_df = converted[is_shifted].reset_index(drop=True)
    return in_dist_df, shifted_df
