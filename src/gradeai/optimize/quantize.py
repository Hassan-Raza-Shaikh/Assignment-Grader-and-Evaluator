"""Efficiency strategy 1: post-training dynamic INT8 quantization of Linear layers.

Uses torch.ao.quantization.quantize_dynamic on CPU and compares test metrics,
checkpoint size (MB), and single-sample CPU latency before vs. after quantization.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from gradeai.data.dataset import GradingCollator, GradingDataset
from gradeai.evaluation.latency import model_size_mb, time_per_sample
from gradeai.models.grader import load_checkpoint
from gradeai.training.train import predict_dataframe
from gradeai.utils.paths import ROOT


def _ensure_quant_engine() -> None:
    """Select an INT8 backend if none is set. Apple-silicon builds ship only 'qnnpack' and default to
    'none', which makes quantize_dynamic fail with 'NoQEngine'. x86 builds already default to fbgemm/x86."""
    qb = torch.backends.quantized
    if qb.engine == "none":
        for eng in ("x86", "fbgemm", "qnnpack"):
            if eng in qb.supported_engines:
                qb.engine = eng
                break


def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    """Apply post-training dynamic INT8 quantization to all Linear layers on CPU."""
    _ensure_quant_engine()
    model = model.cpu().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", UserWarning)
        return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def benchmark_quantization(
    run_dir: str | Path,
    split: str = "test",
    n_runs: int = 50,
) -> dict[str, Any]:
    """Compare FP32 vs. INT8 dynamic quantization on size, CPU latency, and `split` metrics."""
    if split == "shifted":
        raise ValueError("Do not tune or benchmark optimization on the locked shifted set.")

    run_path = Path(run_dir)
    fp32_model, cfg = load_checkpoint(run_path, device="cpu")
    df = pd.read_parquet(ROOT / cfg["data"]["processed_path"])
    if "split" not in df.columns:
        split_df = pd.read_csv(ROOT / cfg["data"]["split_path"])
        df = df.merge(split_df[["example_id", "split"]], on="example_id", how="inner")
    eval_df = df[df["split"] == split].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"])
    max_length = int(cfg["model"]["max_length"])
    batch_size = int(cfg["train"]["batch_size"])
    num_levels = int(cfg["data"]["num_levels"])
    use_image = bool(cfg["model"].get("use_image", False))
    encoding_mode = str(cfg["model"].get("encoding_mode", "cross_encoder"))

    collator = GradingCollator(tokenizer=tokenizer, max_length=max_length, use_image=use_image, encoding_mode=encoding_mode)
    sample_pair = collator([GradingDataset(eval_df, use_image=use_image)[0]])
    sample_inputs = {"input_ids": sample_pair["input_ids"], "attention_mask": sample_pair["attention_mask"]}
    for opt_k in ("token_type_ids", "ref_input_ids", "ref_attention_mask", "ref_token_type_ids", "images", "has_image"):
        if sample_pair.get(opt_k) is not None:
            sample_inputs[opt_k] = sample_pair[opt_k]

    fp32_metrics, _ = predict_dataframe(
        fp32_model, eval_df, tokenizer, max_length=max_length, batch_size=batch_size, device="cpu", num_levels=num_levels, use_image=use_image, encoding_mode=encoding_mode
    )
    fp32_latency = time_per_sample(fp32_model, sample_inputs, device="cpu", n_warmup=5, n_runs=n_runs)
    fp32_size = model_size_mb(run_path / "model.pt")

    int8_model = quantize_dynamic_int8(fp32_model)
    int8_path = run_path / "model_int8.pt"
    torch.save(int8_model.state_dict(), int8_path)
    int8_size = model_size_mb(int8_path)
    int8_latency = time_per_sample(int8_model, sample_inputs, device="cpu", n_warmup=5, n_runs=n_runs)
    int8_metrics, int8_preds = predict_dataframe(
        int8_model, eval_df, tokenizer, max_length=max_length, batch_size=batch_size, device="cpu", num_levels=num_levels, use_image=use_image, encoding_mode=encoding_mode
    )
    int8_preds.to_csv(run_path / f"predictions_{split}_int8.csv", index=False)

    comparison = {
        "run_id": run_path.name,
        "split": split,
        "fp32": {"size_mb": fp32_size, "latency_cpu": fp32_latency, "metrics": fp32_metrics},
        "int8": {"size_mb": int8_size, "latency_cpu": int8_latency, "metrics": int8_metrics},
        "size_reduction_pct": round(100.0 * (fp32_size - int8_size) / max(fp32_size, 1e-6), 2),
        "speedup_median_x": round(fp32_latency["median_ms"] / max(int8_latency["median_ms"], 1e-6), 3),
    }
    with open(run_path / "quantization_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    return comparison
