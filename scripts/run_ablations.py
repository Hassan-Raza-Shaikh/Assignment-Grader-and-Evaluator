"""Run all ablation configs over all seeds in base.yaml and aggregate mean ± std.

Outputs:
  - experiments/results/summary/ablations.csv (numeric mean and std columns)
  - experiments/results/summary/ablations_formatted.csv ("mean ± std" display table)

Usage:
  python scripts/run_ablations.py --mode all        # train + eval + aggregate
  python scripts/run_ablations.py --mode aggregate  # aggregate existing run folders only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gradeai.training.train import evaluate_run, train
from gradeai.utils.config import load_config
from gradeai.utils.paths import RESULTS_DIR

EXPERIMENT_CONFIGS = [
    "experiments/baseline_minilm.yaml",
    "experiments/ablation1_tinybert.yaml",
    "experiments/ablation2_text_image.yaml",
    "experiments/ablation3_attention_fusion.yaml",
    "experiments/ablation4_weighted_loss.yaml",
]

METRIC_KEYS = ["qwk", "mae", "rmse", "pearson", "macro_f1", "macro_recall", "ece"]


def collect_latest_runs(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Collect the latest completed run per (experiment_name, seed) that has metrics_test.json."""
    rows: list[dict] = []
    if not results_dir.exists():
        return pd.DataFrame()

    for run_dir in sorted(results_dir.iterdir()):
        if not run_dir.is_dir() or run_dir.name == "summary":
            continue
        meta_path = run_dir / "meta.json"
        test_path = run_dir / "metrics_test.json"
        if not (meta_path.exists() and test_path.exists()):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics = json.loads(test_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "name": meta["name"],
                "seed": int(meta["seed"]),
                "run_id": run_dir.name,
                "end_time_utc": meta.get("end_time_utc", ""),
                "val_qwk": float(meta.get("best_val_qwk", 0.0)),
                "total_params": meta["parameters"]["total_params"],
                "size_mb": meta["model_size_mb"],
                "latency_ms": meta["latency_cpu"]["median_ms"],
                **{k: float(metrics[k]) for k in METRIC_KEYS if k in metrics},
            }
        )

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("end_time_utc").drop_duplicates(["name", "seed"], keep="last")
    return df.sort_values(["name", "seed"]).reset_index(drop=True)


def aggregate_ablations(results_dir: Path = RESULTS_DIR, summary_dir: Path | None = None, name_suffix: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate per-seed test metrics into mean ± std tables under `results_dir/summary/`."""
    runs_df = collect_latest_runs(results_dir)
    if name_suffix is not None and not runs_df.empty:
        # Keep one family of runs (e.g. "_ft" fine-tuned) so frozen and fine-tuned tables stay separate.
        runs_df = runs_df[runs_df["name"].str.endswith(name_suffix)]
    if runs_df.empty:
        raise RuntimeError(f"No completed runs with metrics_test.json found under {results_dir}")

    summary_dir = summary_dir or results_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    num_cols = [c for c in METRIC_KEYS + ["total_params", "size_mb", "latency_ms"] if c in runs_df.columns]
    grouped = runs_df.groupby("name", sort=False)

    records = []
    formatted_records = []
    for name, g in grouped:
        rec = {"name": name, "n_seeds": len(g)}
        fmt = {"name": name, "n_seeds": len(g)}
        for col in num_cols:
            mean_val = float(g[col].mean())
            std_val = float(g[col].std(ddof=1)) if len(g) > 1 else 0.0
            rec[f"{col}_mean"] = round(mean_val, 4)
            rec[f"{col}_std"] = round(std_val, 4)
            if col == "total_params":
                fmt[col] = f"{int(round(mean_val)):,}"
            elif col in {"size_mb", "latency_ms"}:
                fmt[col] = f"{mean_val:.2f} ± {std_val:.2f}"
            else:
                fmt[col] = f"{mean_val:.4f} ± {std_val:.4f}"
        records.append(rec)
        formatted_records.append(fmt)

    raw_out = pd.DataFrame(records)
    fmt_out = pd.DataFrame(formatted_records)
    raw_out.to_csv(summary_dir / "ablations.csv", index=False)
    fmt_out.to_csv(summary_dir / "ablations_formatted.csv", index=False)
    return raw_out, fmt_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="all", choices=["all", "aggregate"])
    parser.add_argument("--configs", nargs="*", default=EXPERIMENT_CONFIGS)
    parser.add_argument("--resume", action="store_true", help="Skip (name, seed) runs that already have metrics_test.json.")
    args = parser.parse_args()

    completed: set[tuple[str, int]] = set()
    if args.resume:
        prev = collect_latest_runs(RESULTS_DIR)
        if not prev.empty:
            completed = set(zip(prev["name"].astype(str), prev["seed"].astype(int)))

    if args.mode == "all":
        for cfg_rel in args.configs:
            cfg = load_config(cfg_rel)
            run_name = str(cfg.get("name", Path(cfg_rel).stem))
            for seed in cfg["train"]["seeds"]:
                if (run_name, int(seed)) in completed:
                    print(f"[resume] Skipping already completed run: {run_name} seed={seed}", flush=True)
                    continue
                run_dir = train(cfg, seed=int(seed))
                evaluate_run(run_dir, split="test")
                aggregate_ablations(RESULTS_DIR)

    raw_out, fmt_out = aggregate_ablations(RESULTS_DIR)
    print(fmt_out.to_string(index=False))


if __name__ == "__main__":
    main()
