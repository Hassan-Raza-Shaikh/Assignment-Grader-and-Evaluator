"""Column names of the common dataset table. Mirrors docs/data/dataset_schema.md; keep both in sync."""

REQUIRED_COLUMNS = [
    "example_id",
    "source",
    "is_synthetic",
    "assignment_id",
    "question_id",
    "student_id",
    "question_text",
    "answer_type",
    "rubric_criterion_id",
    "rubric_criterion",
    "max_marks",
    "answer_text",
    "human_marks",
    "score_level",
]

OPTIONAL_COLUMNS = [
    "reference_answer",
    "answer_image_path",
    "human_feedback",
    "page_number",
    "evidence_region",
    "annotator_id",
    "second_rater_marks",
    "adjudicated",
    "rubric_version",
    "split",
]

ANSWER_TYPES = {"theory", "math", "code", "diagram"}


def validate(df) -> None:
    """Raise ValueError if a dataframe is missing required columns or has bad values."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    bad_types = set(df["answer_type"]) - ANSWER_TYPES
    if bad_types:
        raise ValueError(f"unknown answer_type values: {sorted(bad_types)}")
    if (df["human_marks"] < 0).any() or (df["human_marks"] > df["max_marks"]).any():
        raise ValueError("human_marks must be within [0, max_marks]")
    if df["example_id"].duplicated().any():
        raise ValueError("example_id must be unique")


def marks_to_level(marks: float, max_marks: float, num_levels: int) -> int:
    """Map marks to the nearest of `num_levels` evenly spaced levels (DECISIONS D3)."""
    if max_marks <= 0:
        raise ValueError("max_marks must be positive")
    frac = min(max(marks / max_marks, 0.0), 1.0)
    return int(round(frac * (num_levels - 1)))
