"""Model size and single-sample latency measurement (DECISIONS D5).

One sample = one preprocessed answer x criterion forward pass at batch size 1.
PDF rendering, OCR, and LLM calls are timed separately.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total, trainable, and frozen parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "frozen_params": int(total - trainable),
    }


def model_size_mb(path: str | Path) -> float:
    """Return checkpoint file size in megabytes."""
    return round(Path(path).stat().st_size / (1024 * 1024), 3)


@torch.no_grad()
def time_per_sample(
    model: nn.Module,
    sample_inputs: dict[str, torch.Tensor],
    device: str | torch.device = "cpu",
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict[str, float]:
    """Measure batch-size-1 inference latency (median, p95, mean in ms)."""
    model = model.to(device)
    model.eval()
    moved = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in sample_inputs.items()
    }

    is_cuda = torch.device(device).type == "cuda"
    for _ in range(n_warmup):
        _ = model(**moved)
        if is_cuda:
            torch.cuda.synchronize()

    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model(**moved)
        if is_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=float)
    return {
        "device": str(device),
        "n_runs": int(n_runs),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }
