"""Resumable local/Colab runner for all remaining Classify experiments, optimization, and trust analysis.

Skips any (config_name, seed) that already has metrics_test.json in experiments/results/
and updates summary/ablations.csv incrementally after every completed run.

Usage:
    python -u scripts/run_remaining_experiments.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import torch
from transformers import AutoTokenizer

from gradeai.evaluation.calibration import (
    apply_temperature,
    choose_threshold,
    fit_temperature,
    high_cost_recall,
    plot_risk_coverage,
    reliability_diagram,
)
from gradeai.evaluation.metrics import ece
from gradeai.evaluation.robustness import run_perturbation_suite
from gradeai.models.grader import load_checkpoint
from gradeai.optimize import benchmark_quantization, distill_student, plot_pareto
from gradeai.training.train import evaluate_run, train
from gradeai.utils.config import load_config
from gradeai.utils.paths import DATA_DIR, RESULTS_DIR
from run_ablations import aggregate_ablations, collect_latest_runs

ORDERED_CONFIGS = [
    "experiments/ablation4_weighted_loss.yaml",
    "experiments/baseline_minilm.yaml",
    "experiments/ablation1_tinybert.yaml",
    "experiments/ablation2_text_image.yaml",
    "experiments/ablation3_attention_fusion.yaml",
]


def main() -> None:
    prev = collect_latest_runs(RESULTS_DIR)
    completed: set[tuple[str, int]] = set()
    if not prev.empty:
        for _, row in prev.iterrows():
            cfg_p = RESULTS_DIR / str(row["run_id"]) / "config.yaml"
            if cfg_p.exists() and "encoding_mode: siamese" in cfg_p.read_text(encoding="utf-8"):
                completed.add((str(row["name"]), int(row["seed"])))

    for cfg_rel in ORDERED_CONFIGS:
        cfg = load_config(cfg_rel)
        run_name = str(cfg.get("name", Path(cfg_rel).stem))
        for seed in cfg["train"]["seeds"]:
            s_int = int(seed)
            if (run_name, s_int) in completed:
                print(f"[resume] Skipping already completed: {run_name} seed={s_int}", flush=True)
                continue
            print(f"\n=== Starting {run_name} seed={s_int} ===", flush=True)
            run_dir = train(cfg, seed=s_int)
            evaluate_run(run_dir, split="test")
            completed.add((run_name, s_int))
            aggregate_ablations(RESULTS_DIR)

    raw_df, fmt_df = aggregate_ablations(RESULTS_DIR)
    print("\n=== Ablations Summary (Mean ± Std) ===", flush=True)
    print(fmt_df.to_string(index=False), flush=True)

    runs_df = collect_latest_runs(RESULTS_DIR)
    best_row = runs_df.sort_values("val_qwk", ascending=False).iloc[0]
    best_name = str(best_row["name"])
    teacher_run = RESULTS_DIR / str(best_row["run_id"])
    print(f"\n=== Best run by validation QWK: {teacher_run.name} ===", flush=True)

    quant_cmp = benchmark_quantization(teacher_run, split="test")

    # Distill into TinyBERT student (skip if already exists)
    student_rows = runs_df[runs_df["name"] == "distill_tinybert"]
    if not student_rows.empty:
        student_run = RESULTS_DIR / str(student_rows.iloc[0]["run_id"])
        student_test = json.loads((student_run / "metrics_test.json").read_text(encoding="utf-8"))
    else:
        student_cfg = load_config("experiments/distill_tinybert.yaml")
        student_run = distill_student(teacher_run, student_cfg, seed=0)
        student_test = evaluate_run(student_run, split="test")
    student_meta = json.loads((student_run / "meta.json").read_text(encoding="utf-8"))

    records = [
        {
            "name": str(r["name"]),
            "qwk": float(r["qwk_mean"]),
            "latency_ms": float(r["latency_ms_mean"]),
            "size_mb": float(r["size_mb_mean"]),
        }
        for _, r in raw_df.iterrows()
    ] + [
        {
            "name": f"{best_name}_INT8",
            "qwk": float(quant_cmp["int8"]["metrics"]["qwk"]),
            "latency_ms": float(quant_cmp["int8"]["latency_cpu"]["median_ms"]),
            "size_mb": float(quant_cmp["int8"]["size_mb"]),
        },
        {
            "name": "distill_tinybert",
            "qwk": float(student_test["qwk"]),
            "latency_ms": float(student_meta["latency_cpu"]["median_ms"]),
            "size_mb": float(student_meta["model_size_mb"]),
        },
    ]
    plot_pareto(records, RESULTS_DIR / "summary" / "pareto_tradeoff.png")

    # Trust analysis & single-shot shifted evaluation
    summary_dir = RESULTS_DIR / "summary"
    val_preds = pd.read_csv(teacher_run / "val_predictions.csv")
    logit_cols = [c for c in val_preds.columns if c.startswith("logit_")]
    prob_cols = [c for c in val_preds.columns if c.startswith("prob_")]
    val_logits = val_preds[logit_cols].to_numpy()
    val_labels = val_preds["true_level"].to_numpy()

    temp = fit_temperature(val_logits, val_labels)
    val_probs_after = apply_temperature(val_logits, temp)
    val_conf = val_probs_after.max(axis=1)
    val_correct = (val_probs_after.argmax(axis=1) == val_labels).astype(int)
    thresh_info = choose_threshold(val_conf, val_correct, max_risk=0.15)

    reliability_diagram(val_preds[prob_cols].to_numpy(), val_probs_after, val_labels, summary_dir / "reliability_diagram.png")
    plot_risk_coverage(val_conf, val_correct, summary_dir / "risk_coverage.png", chosen_threshold=thresh_info["threshold"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_checkpoint(teacher_run, device=device)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"])
    df_all = pd.read_parquet(DATA_DIR / "processed" / "examples.parquet")
    test_df = df_all[df_all["split"] == "test"].reset_index(drop=True)
    rob_df = run_perturbation_suite(model, test_df, tok, cfg, device=device)
    rob_df.to_csv(summary_dir / "robustness.csv", index=False)

    os.environ["GRADEAI_ALLOW_SHIFTED"] = "1"
    shifted_m = evaluate_run(teacher_run, split="shifted")
    sh_preds = pd.read_csv(teacher_run / "predictions_shifted.csv")
    sh_probs = apply_temperature(sh_preds[logit_cols].to_numpy(), temp)
    sh_flagged = sh_probs.max(axis=1) < thresh_info["threshold"]
    trust_summary = {
        "final_run_id": teacher_run.name,
        "temperature": round(temp, 4),
        "ece_val_before": round(ece(val_preds[prob_cols].to_numpy(), val_labels), 4),
        "ece_val_after": round(ece(val_probs_after, val_labels), 4),
        **thresh_info,
        "shifted_ece_after_T": round(ece(sh_probs, sh_preds["true_level"].to_numpy()), 4),
        "shifted_high_cost_recall": round(
            high_cost_recall(sh_preds["true_level"], sh_preds["pred_level"], sh_flagged), 4
        ),
        "shifted_metrics": shifted_m,
    }
    (summary_dir / "trust_summary.json").write_text(json.dumps(trust_summary, indent=2), encoding="utf-8")
    print("\n=== ALL EXPERIMENTS COMPLETE ===", flush=True)
    print(json.dumps(trust_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
