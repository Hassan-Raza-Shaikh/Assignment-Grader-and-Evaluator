"""Loader for the Short Answer Feedback (SAF) Communication Networks English dataset.

Source: Short-Answer-Feedback/saf_communication_networks_english (CC-BY-4.0).
Maps each answer to the common Classify schema using question-level holistic criterion C1.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from gradeai.data.schema import marks_to_level
from gradeai.utils.paths import DATA_DIR


def _question_id(question_text: str) -> str:
    digest = hashlib.sha1(question_text.strip().encode("utf-8")).hexdigest()[:10]
    return f"saf_{digest}"


def _convert_frame(df: pd.DataFrame, assignment_id: str, num_levels: int) -> pd.DataFrame:
    # SAF questions have different max scores (0.5, 1.0, 1.5, 2.0, 2.5, 3.5); infer per-question max.
    q_norm = df["question"].astype(str).str.strip()
    max_per_q = df.groupby(q_norm)["score"].transform("max").astype(float).clip(lower=1e-6)
    qids = q_norm.map(_question_id)
    scores = df["score"].astype(float)

    out = pd.DataFrame(
        {
            "example_id": [
                f"saf:{qid}:{sid}:C1" for qid, sid in zip(qids, df["id"].astype(str))
            ],
            "source": "saf_comm_net",
            "is_synthetic": False,
            "assignment_id": assignment_id,
            "question_id": qids,
            "student_id": df["id"].astype(str),
            "question_text": q_norm,
            "answer_type": "theory",
            "rubric_criterion_id": "C1",
            "rubric_criterion": "Conceptual accuracy and completeness relative to the reference answer.",
            "reference_answer": df["reference_answer"].astype(str).str.strip(),
            "max_marks": max_per_q,
            "answer_text": df["provided_answer"].astype(str).str.strip(),
            "answer_image_path": None,
            "human_marks": scores,
            "score_level": [
                marks_to_level(float(m), float(mx), num_levels)
                for m, mx in zip(scores, max_per_q)
            ],
            "human_feedback": df["answer_feedback"].astype(str).str.strip(),
            "page_number": pd.NA,
            "evidence_region": None,
            "annotator_id": "saf_expert",
            "second_rater_marks": pd.NA,
            "adjudicated": True,
            "rubric_version": "saf_v1",
        }
    )
    return out


def load_saf(raw_dir: Path | None = None, num_levels: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load SAF parquet files into (in_dist_df, shifted_df) in the common schema."""
    saf_dir = (raw_dir or DATA_DIR / "raw") / "saf"
    in_dist_parts = [
        pd.read_parquet(saf_dir / "train.parquet"),
        pd.read_parquet(saf_dir / "validation.parquet"),
        pd.read_parquet(saf_dir / "test_unseen_answers.parquet"),
    ]
    in_dist_raw = pd.concat(in_dist_parts, ignore_index=True)
    shifted_raw = pd.read_parquet(saf_dir / "test_unseen_questions.parquet")

    in_dist_df = _convert_frame(in_dist_raw, assignment_id="saf_in_dist", num_levels=num_levels)
    shifted_df = _convert_frame(shifted_raw, assignment_id="saf_unseen_questions", num_levels=num_levels)
    return in_dist_df, shifted_df
