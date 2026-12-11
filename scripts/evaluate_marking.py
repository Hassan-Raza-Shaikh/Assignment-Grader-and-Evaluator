"""Score a marking run against the instructor's marks (students anonymised as S1, S2, ...).

Example:
    python scripts/evaluate_marking.py --run data/marking/runs/<run_id> \
        --marks data/marking/<batch>/instructor_marks.csv --out experiments/results/summary/<batch>/<name>
The marks CSV is `student,part,marks` (one row per part) or `student,1a,1b,...` (one row per student);
`student` is any text in the app's student id, roll number or file name, e.g. the registration number.
Writes metrics.json and per_part.csv (anonymised, safe to commit) and prints the summary.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from gradeai.marking.evaluate import evaluate_results_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Run folder holding results.json (or the file itself)")
    ap.add_argument("--marks", required=True, help="Instructor marks CSV")
    ap.add_argument("--out", help="Folder for metrics.json and per_part.csv")
    a = ap.parse_args()
    run = Path(a.run)
    summary, rows = evaluate_results_file(run / "results.json" if run.is_dir() else run, a.marks)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(summary, indent=1))
        with open(out / "per_part.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
