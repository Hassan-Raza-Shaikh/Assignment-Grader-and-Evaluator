"""Evaluation metrics (spec §12.4).

Labels are ordinal score levels 0..K-1 (DECISIONS D3). Mark-level errors (MAE/RMSE) take marks, not
levels, so they stay meaningful when criteria have different maxima.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def qwk(y_true, y_pred) -> float:
    """Quadratic weighted kappa on integer levels: agreement that penalises big misses more."""
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def pearson(y_true, y_pred) -> float:
    return float(pearsonr(np.asarray(y_true, float), np.asarray(y_pred, float))[0])


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def macro_recall(y_true, y_pred) -> float:
    return float(recall_score(y_true, y_pred, average="macro", zero_division=0))


def ece(probs, y_true, n_bins: int = 15) -> float:
    """Top-label expected calibration error.

    probs: (N, K) predicted probabilities. Bins samples by max probability and averages
    |accuracy - confidence| weighted by bin size.
    """
    probs = np.asarray(probs, float)
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(total)


def risk_coverage(confidence, correct) -> tuple[np.ndarray, np.ndarray]:
    """Risk-coverage curve for the rejection mechanism.

    Sort by confidence (high first); at each cut-off, coverage = fraction auto-accepted and
    risk = error rate among the accepted. Returns (coverage, risk).
    """
    order = np.argsort(-np.asarray(confidence, float))
    errors = 1.0 - np.asarray(correct, float)[order]
    n = np.arange(1, len(errors) + 1)
    return n / len(errors), np.cumsum(errors) / n


def all_metrics(levels_true, levels_pred, probs=None, marks_true=None, marks_pred=None, n_bins=15) -> dict:
    """Compute every metric that applies to the inputs given."""
    out = {
        "qwk": qwk(levels_true, levels_pred),
        "macro_f1": macro_f1(levels_true, levels_pred),
        "macro_recall": macro_recall(levels_true, levels_pred),
        "accuracy": float(np.mean(np.asarray(levels_true) == np.asarray(levels_pred))),
    }
    if marks_true is not None and marks_pred is not None:
        out.update(mae=mae(marks_true, marks_pred), rmse=rmse(marks_true, marks_pred),
                   pearson=pearson(marks_true, marks_pred))
    if probs is not None:
        out["ece"] = ece(probs, levels_true, n_bins)
    return out
