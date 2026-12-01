"""The locked shifted test set.

Course rule: the shifted set is never used for training, tuning, early stopping, calibration,
threshold selection or model selection, and it is reported once. This loader enforces that by
refusing to open the file unless GRADEAI_ALLOW_SHIFTED=1, and it appends every access to a log
that can be shown in the report as evidence.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
from pathlib import Path

import pandas as pd

from gradeai.utils.paths import RESULTS_DIR, SHIFTED_DIR

ACCESS_LOG = RESULTS_DIR / "shifted_access_log.csv"


class ShiftedSetLocked(PermissionError):
    pass


def load_shifted_test(purpose: str, path: Path | None = None, log_path: Path = ACCESS_LOG) -> pd.DataFrame:
    """Load the shifted test set. `purpose` is written to the access log; say which run and why."""
    if os.environ.get("GRADEAI_ALLOW_SHIFTED") != "1":
        raise ShiftedSetLocked(
            "The shifted test set is locked. Set GRADEAI_ALLOW_SHIFTED=1 only for the single final "
            "evaluation of the chosen model (see CLAUDE.md rule 3)."
        )
    path = path or SHIFTED_DIR / "shifted_test.parquet"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp_utc", "purpose", "path"])
        w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(), purpose, str(path)])
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
