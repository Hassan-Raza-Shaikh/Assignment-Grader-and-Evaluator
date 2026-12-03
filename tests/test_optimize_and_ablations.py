"""Unit tests for Phase 4: INT8 quantization, knowledge distillation, Pareto, ablation aggregation."""

import json

import pandas as pd
import torch

from gradeai.optimize import compute_pareto_mask, distillation_loss, plot_pareto, quantize_dynamic_int8
from gradeai.models.grader import build_model
from gradeai.utils.config import load_config
from scripts.run_ablations import aggregate_ablations


def test_quantize_dynamic_int8_preserves_shape():
    cfg = load_config("experiments/baseline_minilm.yaml")
    model = build_model(cfg)
    q_model = quantize_dynamic_int8(model)
    logits = q_model(
        input_ids=torch.ones((2, 12), dtype=torch.long),
        attention_mask=torch.ones((2, 12), dtype=torch.long),
    )
    assert logits.shape == (2, 5)


def test_distillation_loss_scalar_and_grad():
    s_logits = torch.randn(4, 5, requires_grad=True)
    t_logits = torch.randn(4, 5)
    labels = torch.tensor([0, 2, 4, 3])
    loss = distillation_loss(s_logits, t_logits, labels, alpha=0.5, temperature=2.0)
    assert loss.ndim == 0 and float(loss) > 0.0
    loss.backward()
    assert s_logits.grad is not None


def test_pareto_mask_and_plot(tmp_path):
    records = [
        {"name": "A_fast_good", "qwk": 0.78, "latency_ms": 20.0, "size_mb": 40.0},
        {"name": "B_slow_better", "qwk": 0.82, "latency_ms": 45.0, "size_mb": 85.0},
        {"name": "C_dominated", "qwk": 0.75, "latency_ms": 50.0, "size_mb": 90.0},
    ]
    df = pd.DataFrame(records)
    mask = compute_pareto_mask(df, quality_col="qwk", cost_col="latency_ms")
    assert mask.tolist() == [True, True, False]
    out_png = plot_pareto(records, tmp_path / "pareto.png")
    assert out_png.exists() and out_png.stat().st_size > 0


def test_aggregate_ablations_mean_std(tmp_path):
    for seed, qwk in [(0, 0.70), (1, 0.74), (2, 0.72)]:
        rdir = tmp_path / f"baseline_minilm_seed{seed}_20261201-120000"
        rdir.mkdir()
        (rdir / "meta.json").write_text(
            json.dumps(
                {
                    "name": "baseline_minilm",
                    "seed": seed,
                    "end_time_utc": f"2026-12-01T12:0{seed}:00Z",
                    "best_val_qwk": qwk,
                    "parameters": {"total_params": 22763141},
                    "model_size_mb": 86.8,
                    "latency_cpu": {"median_ms": 46.8},
                }
            )
        )
        (rdir / "metrics_test.json").write_text(
            json.dumps({"qwk": qwk, "mae": 0.5, "rmse": 0.7, "pearson": 0.75, "macro_f1": 0.6, "macro_recall": 0.6, "ece": 0.08})
        )
    raw_df, fmt_df = aggregate_ablations(tmp_path)
    assert raw_df.iloc[0]["n_seeds"] == 3
    assert raw_df.iloc[0]["qwk_mean"] == 0.72
    assert "±" in fmt_df.iloc[0]["qwk"]
    assert (tmp_path / "summary" / "ablations.csv").exists()
