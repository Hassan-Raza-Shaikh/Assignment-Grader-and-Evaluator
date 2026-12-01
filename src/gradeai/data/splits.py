"""Leakage-safe train/val/test splits.

All rows that share a group (by default `question_id`) land in the same split, so the model is
always tested on questions it never saw in training. Splitting by individual answer would leak the
question and reference answer across splits and inflate every metric (spec §11.5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def group_split(
    df: pd.DataFrame,
    group_col: str = "question_id",
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> pd.Series:
    """Return a Series (aligned to df.index) with values 'train' / 'val' / 'test'.

    Groups are shuffled with `seed`, then assigned greedily so each split's ROW count is close to
    its ratio. Deterministic for a given df and seed.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    sizes = df.groupby(group_col).size()
    rng = np.random.default_rng(seed)
    groups = sizes.index.to_numpy()
    rng.shuffle(groups)

    names = ("train", "val", "test")
    targets = np.array(ratios) * len(df)
    filled = np.zeros(3)
    assignment: dict = {}
    for g in groups:
        # Put the group where it is most under target (relative to the target size).
        deficit = (targets - filled) / np.maximum(targets, 1)
        k = int(np.argmax(deficit))
        assignment[g] = names[k]
        filled[k] += sizes[g]
    return df[group_col].map(assignment).rename("split")


def check_no_group_overlap(df: pd.DataFrame, split: pd.Series, group_col: str = "question_id") -> None:
    """Raise if any group appears in more than one split."""
    per_group = df.assign(split=split).groupby(group_col)["split"].nunique()
    leaked = per_group[per_group > 1]
    if len(leaked):
        raise AssertionError(f"groups in more than one split: {list(leaked.index)[:10]}")
