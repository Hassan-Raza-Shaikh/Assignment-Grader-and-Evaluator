"""Pareto frontier computation and visualization for quality vs. efficiency (spec §13)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def compute_pareto_mask(df: pd.DataFrame, quality_col: str = "qwk", cost_col: str = "latency_ms") -> pd.Series:
    """Return boolean Series marking non-dominated points (higher quality, lower cost)."""
    is_pareto = []
    for i, row in df.iterrows():
        dominated = (
            (df[quality_col] >= row[quality_col])
            & (df[cost_col] <= row[cost_col])
            & ((df[quality_col] > row[quality_col]) | (df[cost_col] < row[cost_col]))
        ).any()
        is_pareto.append(not bool(dominated))
    return pd.Series(is_pareto, index=df.index)


def plot_pareto(records: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Plot QWK vs. CPU latency (ms) and QWK vs. model size (MB) with Pareto frontiers."""
    df = pd.DataFrame(records)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, cost_col, xlabel in [
        (axes[0], "latency_ms", "CPU Single-Sample Latency (ms) [lower is better]"),
        (axes[1], "size_mb", "Checkpoint Size (MB) [lower is better]"),
    ]:
        mask = compute_pareto_mask(df, quality_col="qwk", cost_col=cost_col)
        frontier = df[mask].sort_values(cost_col)
        dominated = df[~mask]

        if len(dominated):
            ax.scatter(dominated[cost_col], dominated["qwk"], color="#94A3B8", s=70, label="Dominated")
        ax.scatter(frontier[cost_col], frontier["qwk"], color="#0F766E", s=95, zorder=3, label="Pareto frontier")
        if len(frontier) > 1:
            ax.plot(frontier[cost_col], frontier["qwk"], color="#0F766E", linestyle="--", linewidth=1.5, zorder=2)

        for _, r in df.iterrows():
            ax.annotate(str(r["name"]), (r[cost_col], r["qwk"]), textcoords="offset points", xytext=(5, 5), fontsize=8)

        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test QWK [higher is better]")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Classify Quality vs. Efficiency Pareto Analysis", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out
