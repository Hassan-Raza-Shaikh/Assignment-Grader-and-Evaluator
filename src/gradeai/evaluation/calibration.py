"""Calibration and rejection helpers (spec §14.2).

- fit_temperature(val_logits, val_labels) -> T (fit strictly on VALIDATION only)
- apply_temperature(logits, T) -> calibrated probabilities
- choose_threshold(val_conf, val_correct, max_risk) -> threshold & val stats
- high_cost_error_mask / high_cost_recall (from docs/requirements_spec.md §3)
- reliability_diagram and risk_coverage plots
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from gradeai.evaluation.metrics import ece, risk_coverage


def fit_temperature(val_logits: np.ndarray | torch.Tensor, val_labels: np.ndarray | torch.Tensor) -> float:
    """Fit scalar temperature T > 0 minimizing NLL on validation logits only."""
    logits_t = torch.as_tensor(val_logits, dtype=torch.float32)
    labels_t = torch.as_tensor(val_labels, dtype=torch.long)

    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=1e-3, max=100.0)
        loss = loss_fn(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_temp).clamp(min=1e-3, max=100.0).item())


def apply_temperature(logits: np.ndarray | torch.Tensor, temperature: float) -> np.ndarray:
    """Return calibrated softmax probabilities for (N, K) logits."""
    logits_t = torch.as_tensor(logits, dtype=torch.float32) / float(temperature)
    return torch.softmax(logits_t, dim=-1).cpu().numpy()


def choose_threshold(
    val_conf: np.ndarray | list[float],
    val_correct: np.ndarray | list[int | bool],
    max_risk: float = 0.15,
) -> dict[str, float]:
    """Select lowest confidence threshold achieving error rate <= `max_risk` on validation."""
    conf = np.asarray(val_conf, dtype=float)
    corr = np.asarray(val_correct, dtype=float)
    order = np.argsort(-conf)
    sorted_conf = conf[order]
    cov, risk = risk_coverage(conf, corr)

    valid_idx = np.where(risk <= max_risk)[0]
    if len(valid_idx) > 0:
        # Pick maximum coverage (last index) still within allowed risk.
        pick = int(valid_idx[-1])
    else:
        # Fallback: minimum-risk non-empty prefix (at least 10% or top sample).
        min_idx = max(0, int(0.1 * len(risk)) - 1)
        pick = int(np.argmin(risk[min_idx:]) + min_idx)

    return {
        "threshold": round(float(sorted_conf[pick]), 4),
        "val_coverage": round(float(cov[pick]), 4),
        "val_risk": round(float(risk[pick]), 4),
    }


def high_cost_error_mask(
    true_levels: np.ndarray | list[int],
    pred_levels: np.ndarray | list[int],
    num_levels: int = 5,
) -> np.ndarray:
    """Identify high-cost grading errors defined in docs/requirements_spec.md §3.

    High-cost if:
      - false credit: true_level == 0 and pred_frac >= 0.5
      - false zero:   true_frac >= 0.5 and pred_level == 0
      - large miss:   |true_level - pred_level| >= 2
    """
    yt = np.asarray(true_levels, dtype=int)
    yp = np.asarray(pred_levels, dtype=int)
    denom = max(num_levels - 1, 1)
    yt_frac = yt / denom
    yp_frac = yp / denom
    false_credit = (yt == 0) & (yp_frac >= 0.5)
    false_zero = (yt_frac >= 0.5) & (yp == 0)
    large_miss = np.abs(yt - yp) >= 2
    return false_credit | false_zero | large_miss


def high_cost_recall(
    true_levels: np.ndarray | list[int],
    pred_levels: np.ndarray | list[int],
    review_flagged: np.ndarray | list[bool],
    num_levels: int = 5,
) -> float:
    """Fraction of high-cost errors caught by `review_flagged`."""
    hc = high_cost_error_mask(true_levels, pred_levels, num_levels=num_levels)
    if not hc.any():
        return 1.0
    flagged = np.asarray(review_flagged, dtype=bool)
    return float(flagged[hc].mean())


def reliability_diagram(
    probs_before: np.ndarray,
    probs_after: np.ndarray,
    labels: np.ndarray,
    out_path: str | Path,
    n_bins: int = 15,
) -> Path:
    """Save before/after temperature-scaling reliability diagram."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    y = np.asarray(labels, dtype=int)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = 1.0 / n_bins

    for ax, probs, title in [
        (axes[0], probs_before, "Before Temperature Scaling"),
        (axes[1], probs_after, "After Temperature Scaling"),
    ]:
        conf = probs.max(axis=1)
        correct = (probs.argmax(axis=1) == y).astype(float)
        accs = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            accs.append(float(correct[m].mean()) if m.any() else 0.0)

        ece_val = ece(probs, y, n_bins=n_bins)
        ax.bar(centers, accs, width=width * 0.9, color="#2B6CB0", edgecolor="white", alpha=0.85, label="Accuracy")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(f"{title}\nECE = {ece_val:.4f}")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_risk_coverage(
    confidence: np.ndarray,
    correct: np.ndarray,
    out_path: str | Path,
    chosen_threshold: float | None = None,
) -> Path:
    """Save risk-coverage curve for the human-review rejection mechanism."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cov, risk = risk_coverage(confidence, correct)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(cov, risk, color="#0F766E", linewidth=2.0, label="Risk–Coverage")
    if chosen_threshold is not None:
        accepted = np.asarray(confidence) >= chosen_threshold
        if accepted.any():
            op_cov = float(accepted.mean())
            op_risk = float(1.0 - np.asarray(correct, dtype=float)[accepted].mean())
            ax.scatter([op_cov], [op_risk], color="#B45309", s=80, zorder=4, label=f"Threshold {chosen_threshold:.2f}")
    ax.set_xlabel("Coverage (Fraction Auto-Accepted)")
    ax.set_ylabel("Risk (Error Rate Among Accepted)")
    ax.set_title("Rejection Risk–Coverage Trade-off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(0.35, float(risk.max()) * 1.1))
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)
    return out
