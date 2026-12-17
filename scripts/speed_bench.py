"""Time the marking app's speed options on a few scripts (DECISIONS D16). Thin wrapper over
gradeai.marking.speed; see that module for how runs are kept honest (mains power, no sleep).

    python scripts/speed_bench.py --folder data/marking/timing/scripts --rubric data/marking/real_a2/rubric.json \
        --reference data/marking/timing/reference_3.csv [--arms baseline group ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gradeai.marking.llm import DEFAULT_MODEL
from gradeai.marking.speed import run_arm

# One setting changed per arm (CLAUDE.md rule 5). "group" and "short" change only marking, so they reuse the
# baseline's page readings.
REUSE_READINGS = {"group", "short", "short2"}
ARMS = {
    "baseline": {},
    "group": {"GRADEAI_GRADE_GROUP": "problem"},
    "short": {"GRADEAI_SHORT_REASONS": "1"},
    "short2": {"GRADEAI_SHORT_REASONS": "2"},
    "parallel3": {"GRADEAI_STUDENT_WORKERS": "3", "GRADEAI_NUM_CTX": "16384"},
    "image1280": {"GRADEAI_MAX_SIDE": "1280"},
    "qlist60": {"GRADEAI_QLIST_CHARS": "60"},
    "model30b": {},
    "reader4b": {"GRADEAI_READ_MODEL": "qwen3-vl:4b-instruct"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--rubric", required=True)
    ap.add_argument("--reference", required=True, help="Reference marks CSV for these scripts only")
    ap.add_argument("--work", default="data/marking/experiment_runs/speed_D16")
    ap.add_argument("--results", default="experiments/results/speed_D16")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--no-consistency", action="store_true",
                    help="Skip the cross-student check (it only adds flags, never changes marks; saves ~15%%)")
    ap.add_argument("--env", nargs="*", default=[], help="Extra KEY=VALUE settings for a 'combined' arm")
    a = ap.parse_args()
    if a.env:
        ARMS["combined"] = dict(kv.split("=", 1) for kv in a.env)
    work, results = Path(a.work), Path(a.results)
    work.mkdir(parents=True, exist_ok=True)
    for name in a.arms:
        rec = run_arm(
            name, ARMS[name], Path(a.folder), Path(a.rubric), Path(a.reference), work, results,
            model="qwen3-vl:30b-a3b-instruct" if name == "model30b" else DEFAULT_MODEL,
            reuse_reading_from=work / "baseline" / "cache" if name in REUSE_READINGS else None,
            parallel_slots=3 if name == "parallel3" or "GRADEAI_STUDENT_WORKERS" in ARMS[name] else 0,
            consistency=not a.no_consistency,
            say=lambda m: print(m, flush=True))
        acc = rec.get("accuracy", {})
        print(json.dumps({"arm": name, "valid": rec["valid"], "minutes": round(rec["wall_s"] / 60, 1),
                          "part_mae": acc.get("mae"), "exact": acc.get("exact")}), flush=True)


if __name__ == "__main__":
    main()
