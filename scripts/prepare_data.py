"""Build processed in-distribution examples, leakage-safe splits, and the locked shifted test set.

Usage:
    python scripts/prepare_data.py              # uses existing data/raw/
    python scripts/prepare_data.py --download   # downloads SAF + Mohler from Hugging Face first
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from gradeai.data.schema import validate
from gradeai.data.sources import load_mohler, load_saf
from gradeai.data.splits import check_no_group_overlap, group_split
from gradeai.utils.config import load_config
from gradeai.utils.paths import DATA_DIR, SHIFTED_DIR, SPLITS_DIR

_HF_DOWNLOADS = [
    ("Short-Answer-Feedback/saf_communication_networks_english", "data/train-00000-of-00001-33368fd062630adb.parquet", "saf/train.parquet"),
    ("Short-Answer-Feedback/saf_communication_networks_english", "data/validation-00000-of-00001-ac83a9f5b20af433.parquet", "saf/validation.parquet"),
    ("Short-Answer-Feedback/saf_communication_networks_english", "data/test_unseen_answers-00000-of-00001-934b6dd7b400658f.parquet", "saf/test_unseen_answers.parquet"),
    ("Short-Answer-Feedback/saf_communication_networks_english", "data/test_unseen_questions-00000-of-00001-c4d530c0df70ed3d.parquet", "saf/test_unseen_questions.parquet"),
    ("nkazi/MohlerASAG", "data/raw-oe-00001.parquet", "mohler/raw_oe.parquet"),
]


def download_raw_datasets(raw_dir: Path | None = None) -> None:
    """Download CC-BY-4.0 SAF and Mohler parquet files from Hugging Face Hub."""
    from huggingface_hub import hf_hub_download

    base = raw_dir or (DATA_DIR / "raw")
    for repo, filename, target in _HF_DOWNLOADS:
        out = base / target
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
        out.write_bytes(Path(cached).read_bytes())
        print(f"Downloaded {target}")


def _assert_no_shifted_leakage(in_dist_df: pd.DataFrame, shifted_df: pd.DataFrame) -> None:
    """Fail fast if any question_id or question_text overlaps between in-dist and shifted."""
    q_id_overlap = set(in_dist_df["question_id"]) & set(shifted_df["question_id"])
    if q_id_overlap:
        raise AssertionError(f"question_id overlap with shifted set: {sorted(q_id_overlap)[:5]}")
    q_text_overlap = set(in_dist_df["question_text"].str.lower()) & set(
        shifted_df["question_text"].str.lower()
    )
    if q_text_overlap:
        raise AssertionError(f"question_text overlap with shifted set: {len(q_text_overlap)} questions")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="base.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--download", action="store_true", help="Download raw datasets if missing.")
    args = parser.parse_args()

    if args.download or not (DATA_DIR / "raw" / "saf" / "train.parquet").exists():
        download_raw_datasets()

    cfg = load_config(args.config)
    num_levels = int(cfg["data"]["num_levels"])
    group_col = str(cfg["data"]["group_column"])

    saf_in, saf_shifted = load_saf(num_levels=num_levels)
    mohler_in, mohler_shifted = load_mohler(num_levels=num_levels)

    in_dist_df = pd.concat([saf_in, mohler_in], ignore_index=True)
    shifted_df = pd.concat([saf_shifted, mohler_shifted], ignore_index=True)

    validate(in_dist_df)
    validate(shifted_df)
    _assert_no_shifted_leakage(in_dist_df, shifted_df)

    split = group_split(in_dist_df, group_col=group_col, ratios=(0.70, 0.15, 0.15), seed=args.seed)
    check_no_group_overlap(in_dist_df, split, group_col=group_col)
    in_dist_df["split"] = split

    processed_path = DATA_DIR / "processed" / "examples.parquet"
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    in_dist_df.to_parquet(processed_path, index=False)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    split_path = SPLITS_DIR / f"split_seed{args.seed}.csv"
    in_dist_df[["example_id", group_col, "source", "split"]].to_csv(split_path, index=False)

    SHIFTED_DIR.mkdir(parents=True, exist_ok=True)
    shifted_path = SHIFTED_DIR / "shifted_test.parquet"
    shifted_df.to_parquet(shifted_path, index=False)

    print(f"Saved in-distribution dataset: {processed_path} ({len(in_dist_df)} rows)")
    print("Split counts:", in_dist_df["split"].value_counts().to_dict())
    print("By source & split:\n", pd.crosstab(in_dist_df["source"], in_dist_df["split"]))
    print(f"Saved split map: {split_path}")
    print(f"Saved LOCKED shifted set: {shifted_path} ({len(shifted_df)} rows, {shifted_df['question_id'].nunique()} questions)")


if __name__ == "__main__":
    main()
