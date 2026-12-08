"""Compare local VLMs on one batch with known marks (D9): accuracy vs expected marks, speed, flags.

    python scripts/compare_vlms.py --batch data/marking/samples --models qwen3-vl:8b mistral-small3.2:24b

The batch folder needs scripts/, rubric_reference.json (approved) and expected_marks.csv
(student, roll, question, expected_marks) as written by scripts/make_sample_batch.py.
Writes experiments/results/summary/vlm_comparison/<batch name>.csv. Timing is only meaningful on an uncached
run: re-runs reuse cached model replies (data/marking/cache), so check timing_run_dir in the CSV. Results on the synthetic batch
must be labelled synthetic in the report: typed handwriting fonts are easier than real handwriting.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from gradeai.marking.rubric import load_rubric
from gradeai.marking.run import WORK_DIR, run_batch
from gradeai.utils.paths import RESULTS_DIR

OUT = RESULTS_DIR / "summary" / "vlm_comparison"


def score_run(results, expected: pd.DataFrame, flags=()) -> dict:
    """Match students by roll number read from the page (falls back to name), then compare marks.
    Also counts how many wrongly marked parts got at least one flag (what the instructor would review)."""
    flagged = {}
    for f in flags:
        flagged.setdefault((f.student_id, f.question_id), []).append(f.kind)
    rows = []
    for r in results:
        key = expected[expected["roll"].astype(str) == r.roll_number.strip()]
        if key.empty:
            key = expected[expected["student"].str.lower() == r.student_name.strip().lower()]
        if key.empty:  # fall back to the file/folder name, e.g. "sara_ahmed" or "zain"
            sid = r.student_id.lower().replace("_", " ")
            key = expected[expected["student"].str.lower().apply(lambda n: sid in n or n.split()[0] == sid.split()[0])]
            key = key if key["student"].nunique() == 1 else key.iloc[0:0]
        for gq in r.questions:
            exp = key[key["question"].astype(str) == gq.question_id]["expected_marks"]
            rows.append({"student_id": r.student_id, "identified": not key.empty, "read_identity": bool(r.roll_number or r.student_name), "question": gq.question_id,
                         "expected": float(exp.iloc[0]) if len(exp) else None, "awarded": gq.awarded,
                         "second_opinion": gq.second_opinion, "max": gq.max_marks,
                         "flags": ";".join(flagged.get((r.student_id, gq.question_id), []))})
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["expected"])
    out = {
        "students_identified": int(df.groupby("student_id")["identified"].first().sum()),
        "identity_read_from_page": int(df.groupby("student_id")["read_identity"].first().sum()),
        "students": int(df["student_id"].nunique()),
        "parts_scored": int(len(ok)),
        "mae_marks": round((ok["awarded"] - ok["expected"]).abs().mean(), 3) if len(ok) else None,
        "exact_match_pct": round(100 * (ok["awarded"] == ok["expected"]).mean(), 1) if len(ok) else None,
        "within_half_mark_pct": round(100 * ((ok["awarded"] - ok["expected"]).abs() <= 0.5).mean(), 1) if len(ok) else None,
    }
    wrong = ok[ok["awarded"] != ok["expected"]]
    right = ok[ok["awarded"] == ok["expected"]]
    out["wrong_parts"] = int(len(wrong))
    out["wrong_parts_flagged"] = int((wrong["flags"] != "").sum())
    out["correct_parts_flagged"] = int((right["flags"] != "").sum())
    so = ok.dropna(subset=["second_opinion"])
    out["second_opinion_mae"] = round((so["second_opinion"] - so["expected"]).abs().mean(), 3) if len(so) else None
    return out, df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="data/marking/samples")
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    batch = Path(a.batch)
    rubric = load_rubric(batch / "rubric_reference.json")
    expected = pd.read_csv(batch / "expected_marks.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    for model in a.models:
        print(f"\n=== {model} ===", flush=True)
        out = WORK_DIR / "experiment_runs" / f"{datetime.now():%Y%m%d-%H%M%S}_{batch.name}_{model.replace(':', '_')}"
        res = run_batch(batch / "scripts", rubric, model=model, out_dir=out,  # kept out of the app's batch list
                        progress=lambda f, m: print(f"[{f:5.1%}] {m}", flush=True))
        stats, detail = score_run(res["results"], expected, res["flags"])
        detail.to_csv(OUT / f"{batch.name}_{model.replace(':', '_')}_detail.csv", index=False)
        meta = res["meta"]
        summary.append({"model": model, **stats, "pages": meta["pages"], "flags": meta["flags"],
                        "cached": meta.get("new_replies", 1) == 0,
                        "minutes": round(meta["seconds"] / 60, 2),
                        "sec_per_page": round(meta["seconds"] / max(meta["pages"], 1), 1),
                        "run_dir": str(res["out_dir"])})
        print(summary[-1], flush=True)
    path = OUT / f"{batch.name}.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    new = pd.DataFrame(summary)
    new["timing_run_dir"] = new["run_dir"].map(lambda d: Path(d).name)
    if not old.empty:
        # A re-run whose reading and marking all came from the reply cache is not a speed measurement;
        # keep the earlier uncached timing instead.
        for i, row in new.iterrows():
            prev = old[old["model"] == row["model"]]
            if row["cached"] and not prev.empty and "timing_run_dir" in prev:
                for col in ("minutes", "sec_per_page", "timing_run_dir"):
                    new.at[i, col] = prev.iloc[0][col]
        old = old[~old["model"].isin(new["model"])]
    pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
