"""Why do fine-tuned models score much higher QWK on validation than on test? (2026-12-04 analysis)

Uses only train/val/test data and saved val/test predictions. It never opens the shifted set.

Pooled QWK over many questions mixes two abilities:
  * between-question: knowing which questions get high marks on average (question difficulty),
  * within-question: ranking answers to the same question from worse to better.
A split whose questions differ a lot in average mark gives more "free" QWK to a model that only
learns difficulty. This script measures both parts per run and split, and also checks whether val
questions are closer to training questions than test questions (a paraphrase-memorisation hypothesis).

Writes to experiments/results/summary/finetune/split_gap/:
  per_run.csv          one row per (run, split): pooled QWK and its components
  by_family_split.csv  mean/std of per_run over seeds and configs
  question_similarity.csv  nearest-training-question TF-IDF similarity + per-question QWK

Usage:
    python scripts/analyze_split_gap.py
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer

from gradeai.evaluation.metrics import qwk
from gradeai.utils.paths import DATA_DIR, RESULTS_DIR

OUT_DIR = RESULTS_DIR / "summary" / "finetune" / "split_gap"
PRED_FILES = {"val": "val_predictions.csv", "test": "predictions_test.csv"}


def load_examples() -> pd.DataFrame:
    df = pd.read_parquet(DATA_DIR / "processed" / "examples.parquet")
    split = pd.read_csv(DATA_DIR / "splits" / "split_seed0.csv")[["example_id", "split"]]
    return df.drop(columns="split", errors="ignore").merge(split, on="example_id")


def decompose(preds: pd.DataFrame) -> dict[str, float]:
    """Pooled QWK plus its between-question and within-question parts for one prediction file."""
    by_q = preds.groupby("question_id").agg(true_mean=("true_level", "mean"), pred_mean=("pred_level", "mean"))
    within = preds.groupby("question_id").apply(
        lambda d: spearmanr(d["true_level"], d["pred_level"]).statistic
        if d["true_level"].nunique() > 1 and d["pred_level"].nunique() > 1 else np.nan,
        include_groups=False,
    )
    # Ceiling for a model that knows ONLY each question's true average mark.
    oracle_pred = preds["question_id"].map(by_q["true_mean"].round().astype(int))
    return {
        "pooled_qwk": qwk(preds["true_level"], preds["pred_level"]),
        "between_q_pearson": pearsonr(by_q["true_mean"], by_q["pred_mean"]).statistic,
        "within_q_spearman_mean": float(np.nanmean(within)),
        "question_mean_oracle_qwk": qwk(preds["true_level"], oracle_pred),
        "n_questions": int(len(by_q)),
    }


def per_question_qwk(preds: pd.DataFrame) -> pd.Series:
    return preds.groupby("question_id").apply(
        lambda d: qwk(d["true_level"], d["pred_level"]) if d["true_level"].nunique() > 1 else np.nan,
        include_groups=False,
    )


def question_similarity(ex: pd.DataFrame) -> pd.DataFrame:
    """Max TF-IDF cosine similarity of each question (+ reference answer) to any TRAINING question."""
    q = ex.groupby("question_id").agg(
        split=("split", "first"), source=("source", "first"),
        question_text=("question_text", "first"), reference_answer=("reference_answer", "first"),
    ).reset_index()
    text = q["question_text"].fillna("") + " " + q["reference_answer"].fillna("")
    x = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit_transform(text)
    is_train = (q["split"] == "train").to_numpy()
    sim = (x @ x[is_train].T).toarray()
    q["nn_train_sim"] = sim.max(axis=1)
    q.loc[is_train, "nn_train_sim"] = np.sort(sim[is_train], axis=1)[:, -2]  # skip self-match
    return q.drop(columns=["reference_answer"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ex = load_examples()
    ids = ex[["example_id", "question_id"]]

    rows = []
    for run_dir in sorted(Path(p) for p in glob.glob(str(RESULTS_DIR / "*_seed*_2026*"))):
        if run_dir.name.startswith("distill"):
            continue
        for split, fname in PRED_FILES.items():
            path = run_dir / fname
            if not path.exists():
                continue
            preds = pd.read_csv(path).merge(ids, on="example_id")
            name, seed = run_dir.name.split("_seed")[0], int(run_dir.name.split("_seed")[1].split("_")[0])
            family = "fine-tuned" if name.endswith("_ft") else "frozen"
            rows.append({"run_id": run_dir.name, "name": name, "seed": seed, "family": family,
                         "split": split, **decompose(preds)})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(OUT_DIR / "per_run.csv", index=False)
    metrics = ["pooled_qwk", "between_q_pearson", "within_q_spearman_mean", "question_mean_oracle_qwk"]
    summary = per_run.groupby(["family", "split"])[metrics].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT_DIR / "by_family_split.csv")
    print(summary.to_string())

    sim = question_similarity(ex)
    final = per_run.loc[(per_run["split"] == "val")].sort_values("pooled_qwk").iloc[-1]["run_id"]
    pq = pd.concat([
        per_question_qwk(pd.read_csv(RESULTS_DIR / final / f).merge(ids, on="example_id"))
        for f in PRED_FILES.values()
    ]).rename(f"qwk_{final}")
    sim = sim.merge(pq, left_on="question_id", right_index=True, how="left")
    sim.to_csv(OUT_DIR / "question_similarity.csv", index=False)
    held = sim[sim["split"].isin(["val", "test"])].dropna(subset=[pq.name])
    rho = spearmanr(held["nn_train_sim"], held[pq.name])
    print("\nNearest-training-question similarity (mean):",
          sim.groupby("split")["nn_train_sim"].mean().round(3).to_dict())
    print(f"Per-question QWK vs similarity ({final}, val+test, n={len(held)}): "
          f"spearman={rho.statistic:.3f}, p={rho.pvalue:.3f}")


if __name__ == "__main__":
    main()
