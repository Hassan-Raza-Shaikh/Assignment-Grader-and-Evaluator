"""Evaluation metrics (spec §12.4).

Labels are ordinal score levels 0..K-1 (DECISIONS D3). Mark-level errors (MAE/RMSE) take marks, not
levels, so they stay meaningful when criteria have different maxima.
"""

from __future__ import annotations

import numpy as np

try:
    from scipy.stats import pearsonr as _scipy_pearsonr
    from sklearn.metrics import (
        cohen_kappa_score as _sk_cohen_kappa,
        f1_score as _sk_f1_score,
        recall_score as _sk_recall_score,
    )
    _HAS_SKLEARN_SCIPY = True
except ImportError:
    # Fallback when scipy/sklearn compiled extensions are blocked (e.g., Windows Application Control).
    _HAS_SKLEARN_SCIPY = False


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def qwk(y_true, y_pred) -> float:
    """Quadratic weighted kappa on integer levels: agreement that penalises big misses more."""
    if _HAS_SKLEARN_SCIPY:
        return float(_sk_cohen_kappa(y_true, y_pred, weights="quadratic"))
    y1 = np.asarray(y_true)
    y2 = np.asarray(y_pred)
    labels = np.unique(np.concatenate([y1, y2]))
    n_classes = len(labels)
    if n_classes <= 1:
        return 1.0
    idx1 = np.searchsorted(labels, y1)
    idx2 = np.searchsorted(labels, y2)
    conf = np.zeros((n_classes, n_classes), dtype=float)
    np.add.at(conf, (idx1, idx2), 1.0)
    hist1 = conf.sum(axis=1)
    hist2 = conf.sum(axis=0)
    expected = np.outer(hist1, hist2) / len(y1)
    grid = np.arange(n_classes, dtype=float)
    weights = (grid[:, None] - grid[None, :]) ** 2 / (n_classes - 1) ** 2
    denom = np.sum(weights * expected)
    return 1.0 if denom == 0 else float(1.0 - np.sum(weights * conf) / denom)


def pearson(y_true, y_pred) -> float:
    if _HAS_SKLEARN_SCIPY:
        return float(_scipy_pearsonr(np.asarray(y_true, float), np.asarray(y_pred, float))[0])
    x = np.asarray(y_true, float)
    y = np.asarray(y_pred, float)
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    return float("nan") if denom == 0.0 else float(np.sum(dx * dy) / denom)


def macro_f1(y_true, y_pred) -> float:
    if _HAS_SKLEARN_SCIPY:
        return float(_sk_f1_score(y_true, y_pred, average="macro", zero_division=0))
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    labels = np.unique(np.concatenate([yt, yp]))
    scores = []
    for c in labels:
        tp = float(np.sum((yt == c) & (yp == c)))
        fp = float(np.sum((yt != c) & (yp == c)))
        fn = float(np.sum((yt == c) & (yp != c)))
        denom = 2.0 * tp + fp + fn
        scores.append(0.0 if denom == 0.0 else (2.0 * tp) / denom)
    return float(np.mean(scores)) if scores else 0.0


def macro_recall(y_true, y_pred) -> float:
    if _HAS_SKLEARN_SCIPY:
        return float(_sk_recall_score(y_true, y_pred, average="macro", zero_division=0))
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    labels = np.unique(np.concatenate([yt, yp]))
    scores = []
    for c in labels:
        tp = float(np.sum((yt == c) & (yp == c)))
        fn = float(np.sum((yt == c) & (yp != c)))
        denom = tp + fn
        scores.append(0.0 if denom == 0.0 else tp / denom)
    return float(np.mean(scores)) if scores else 0.0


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
