"""Resumable runner for the FINE-TUNED experiment family (DECISIONS D7), on CUDA, Apple GPU or CPU.

Mirrors scripts/run_remaining_experiments.py (the frozen family) but:
  - trains only configs/experiments/finetune/*_ft.yaml,
  - writes summaries to experiments/results/summary/finetune/ so the frozen results are untouched,
  - picks the device with gradeai.utils.device.get_device(),
  - runs the shifted evaluation at most once: if summary/finetune/trust_summary.json exists it stops.

The shifted evaluation here is the project's SECOND look at the shifted set (the first was the frozen
family on 2026-12-03). The user approved it on 2026-12-04; it must be disclosed in the report.

Usage:
    PYTORCH_ENABLE_MPS_FALLBACK=1 python -u scripts/run_finetune_experiments.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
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
from gradeai.utils.device import get_device
from gradeai.utils.paths import DATA_DIR, RESULTS_DIR
from run_ablations import aggregate_ablations, collect_latest_runs

SUFFIX = "_ft"
SUMMARY_DIR = RESULTS_DIR / "summary" / "finetune"
DISTILL_CFG = "experiments/finetune/distill_tinybert_ft.yaml"
# Baseline first: if time runs out, the most important comparison point exists.
ORDERED_CONFIGS = [
    "experiments/finetune/baseline_minilm_ft.yaml",
    "experiments/finetune/ablation1_tinybert_ft.yaml",
    "experiments/finetune/ablation4_weighted_loss_ft.yaml",
    "experiments/finetune/ablation2_text_image_ft.yaml",
    "experiments/finetune/ablation3_attention_fusion_ft.yaml",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    trust_path = SUMMARY_DIR / "trust_summary.json"

    prev = collect_latest_runs(RESULTS_DIR)
    completed: set[tuple[str, int]] = set()
    if not prev.empty:
        for _, row in prev[prev["name"].str.endswith(SUFFIX)].iterrows():
            completed.add((str(row["name"]), int(row["seed"])))

    # 1. Baseline + 4 ablations x 3 seeds
    for cfg_rel in ORDERED_CONFIGS:
        cfg = load_config(cfg_rel)
        run_name = str(cfg["name"])
        for seed in cfg["train"]["seeds"]:
            s_int = int(seed)
            if (run_name, s_int) in completed:
                log(f"[resume] skipping completed {run_name} seed={s_int}")
                continue
            log(f"\n=== Starting {run_name} seed={s_int} on {get_device()} ===")
            run_dir = train(cfg, seed=s_int)
            evaluate_run(run_dir, split="test")
            completed.add((run_name, s_int))
            aggregate_ablations(RESULTS_DIR, summary_dir=SUMMARY_DIR, name_suffix=SUFFIX)

    raw_df, fmt_df = aggregate_ablations(RESULTS_DIR, summary_dir=SUMMARY_DIR, name_suffix=SUFFIX)
    log("\n=== Fine-tuned ablations (mean ± std over seeds, test split) ===")
    log(fmt_df.to_string(index=False))

    # 2. Pick the final model by VALIDATION QWK only (never test, never shifted)
    runs_df = collect_latest_runs(RESULTS_DIR)
    runs_df = runs_df[runs_df["name"].str.endswith(SUFFIX) & ~runs_df["name"].str.startswith("distill")]
    best_row = runs_df.sort_values("val_qwk", ascending=False).iloc[0]
    best_name = str(best_row["name"])
    teacher_run = RESULTS_DIR / str(best_row["run_id"])
    log(f"\n=== Best fine-tuned run by validation QWK: {teacher_run.name} ===")

    # 3. Efficiency strategy 1: INT8 dynamic quantization
    quant_cmp = benchmark_quantization(teacher_run, split="test")

    # 4. Efficiency strategy 2: distillation into TinyBERT (skip if already done)
    all_runs = collect_latest_runs(RESULTS_DIR)
    student_rows = all_runs[all_runs["name"] == "distill_tinybert_ft"]
    if not student_rows.empty:
        student_run = RESULTS_DIR / str(student_rows.iloc[0]["run_id"])
        student_test = json.loads((student_run / "metrics_test.json").read_text(encoding="utf-8"))
    else:
        student_run = distill_student(teacher_run, load_config(DISTILL_CFG), seed=0)
        student_test = evaluate_run(student_run, split="test")
    student_meta = json.loads((student_run / "meta.json").read_text(encoding="utf-8"))

    records = [
        {"name": str(r["name"]), "qwk": float(r["qwk_mean"]),
         "latency_ms": float(r["latency_ms_mean"]), "size_mb": float(r["size_mb_mean"])}
        for _, r in raw_df.iterrows()
    ] + [
        {"name": f"{best_name}_INT8", "qwk": float(quant_cmp["int8"]["metrics"]["qwk"]),
         "latency_ms": float(quant_cmp["int8"]["latency_cpu"]["median_ms"]),
         "size_mb": float(quant_cmp["int8"]["size_mb"])},
        {"name": "distill_tinybert_ft", "qwk": float(student_test["qwk"]),
         "latency_ms": float(student_meta["latency_cpu"]["median_ms"]),
         "size_mb": float(student_meta["model_size_mb"])},
    ]
    plot_pareto(records, SUMMARY_DIR / "pareto_tradeoff.png")
    (SUMMARY_DIR / "quantization_comparison.json").write_text(json.dumps(quant_cmp, indent=2, default=str))

    if trust_path.exists():
        log(f"[resume] {trust_path} exists: shifted set already evaluated for this family. Not touching it again.")
        return

    # 5. Calibration + rejection threshold, fitted on VALIDATION only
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
    reliability_diagram(val_preds[prob_cols].to_numpy(), val_probs_after, val_labels,
                        SUMMARY_DIR / "reliability_diagram.png")
    plot_risk_coverage(val_conf, val_correct, SUMMARY_DIR / "risk_coverage.png",
                       chosen_threshold=thresh_info["threshold"])

    # 6. Robustness on the in-distribution test split
    device = get_device()
    model, cfg = load_checkpoint(teacher_run, device=device)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"])
    df_all = pd.read_parquet(DATA_DIR / "processed" / "examples.parquet")
    if "split" not in df_all.columns:
        split_df = pd.read_csv(Path(DATA_DIR).parent / cfg["data"]["split_path"])
        df_all = df_all.merge(split_df[["example_id", "split"]], on="example_id", how="inner")
    test_df = df_all[df_all["split"] == "test"].reset_index(drop=True)
    rob_df = run_perturbation_suite(model, test_df, tok, cfg, device=device)
    rob_df.to_csv(SUMMARY_DIR / "robustness.csv", index=False)

    # 7. Shifted evaluation: ONE run, the final model only (user-approved second look, see docstring)
    os.environ["GRADEAI_ALLOW_SHIFTED"] = "1"
    shifted_m = evaluate_run(teacher_run, split="shifted")
    os.environ["GRADEAI_ALLOW_SHIFTED"] = "0"
    sh_preds = pd.read_csv(teacher_run / "predictions_shifted.csv")
    sh_probs = apply_temperature(sh_preds[logit_cols].to_numpy(), temp)
    sh_flagged = sh_probs.max(axis=1) < thresh_info["threshold"]
    trust_summary = {
        "family": "fine-tuned (D7)",
        "note": "Second look at the shifted set (first: frozen family, 2026-12-03). User-approved 2026-12-04. Disclose in report.",
        "final_run_id": teacher_run.name,
        "device": str(device),
        "temperature": round(temp, 4),
        "ece_val_before": round(ece(val_preds[prob_cols].to_numpy(), val_labels), 4),
        "ece_val_after": round(ece(val_probs_after, val_labels), 4),
        **thresh_info,
        "shifted_ece_after_T": round(ece(sh_probs, sh_preds["true_level"].to_numpy()), 4),
        "shifted_high_cost_recall": round(
            high_cost_recall(sh_preds["true_level"], sh_preds["pred_level"], sh_flagged), 4),
        "shifted_metrics": shifted_m,
    }
    trust_path.write_text(json.dumps(trust_summary, indent=2), encoding="utf-8")
    log("\n=== ALL FINE-TUNED EXPERIMENTS COMPLETE ===")
    log(json.dumps(trust_summary, indent=2))


if __name__ == "__main__":
    main()
