"""Score a marking run against the instructor's marks, with students anonymised (S1, S2, ...).

Why this exists: the app's accuracy on real scripts must come from a results file and a script in the repo
(CLAUDE.md rule 1), and the held-out test must be scored exactly the way the tuning set was. It reports:

- per-part error (mean absolute error, exact, within half a mark) and per-student total error;
- how many answers the app did not find (parts marked with no text of their own);
- whether the review screen's risk levels point the instructor at the wrong marks: for each level, how many
  parts it holds and how many of them are wrong by 1 mark or more;
- the trained scorer's second opinion (CLAUDE.md rule 2): its error on the same parts, and how many of the
  parts it disagrees on (the app's disagreement flag) are really wrong.

Instructor marks come from a CSV the instructor (or a helper script) writes, in either shape:
    long:  student,part,marks          one row per student and part
    wide:  student,1a,1b,...           one row per student
`student` is any text that appears in the app's student id, roll number or file name (a registration number
is the usual choice). Real names and numbers never leave this module: outputs use S1.. in sorted key order.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from gradeai.marking.risk import LEVELS, part_risk
from gradeai.marking.schemas import Flag, StudentResult

WRONG = 1.0  # a mark this far from the instructor's counts as wrong (same threshold as D12)


def load_instructor_marks(path: str | Path) -> dict[str, dict[str, float]]:
    """{student key: {part id: marks}} from a long or wide CSV (see module docstring)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no rows")
    cols = {c.strip().lower(): c for c in rows[0]}
    if "student" not in cols:
        raise ValueError(f"{path} needs a 'student' column")
    marks: dict[str, dict[str, float]] = {}
    if "part" in cols and "marks" in cols:
        for r in rows:
            key = r[cols["student"]].strip()
            part = r[cols["part"]].strip()
            marks.setdefault(key, {})[part] = marks.get(key, {}).get(part, 0.0) + float(r[cols["marks"]] or 0)
    else:
        for r in rows:
            key = r[cols["student"]].strip()
            marks[key] = {c.strip(): float(v or 0) for c, v in r.items() if c != cols["student"] and c.strip()}
    return {k: v for k, v in marks.items() if k}


def _key_for(result: StudentResult, keys: list[str]) -> str | None:
    """The instructor key found in this result's id, roll number or file names; longest wins, so a key
    that is a prefix of another (2023101 vs 20231011) cannot steal its student."""
    hay = " ".join([result.student_id, result.roll_number or ""] + list(result.source_files))
    found = [k for k in keys if k in hay]
    return max(found, key=len) if found else None


def evaluate_run(results: list[StudentResult], flags: list[Flag],
                 instructor: dict[str, dict[str, float]]) -> tuple[dict, list[dict]]:
    """(summary, per-part rows). A student the app split into several results (identity error) is
    recombined part by part, taking the piece where the answer was found; the split itself is counted."""
    keys = sorted(instructor)
    anon = {k: f"S{i}" for i, k in enumerate(keys, 1)}
    parts = sorted({p for m in instructor.values() for p in m})
    flag_kinds: dict[tuple[str, str], set[str]] = {}
    for f in flags:
        if f.question_id:
            flag_kinds.setdefault((f.student_id, f.question_id), set()).add(f.kind)

    best: dict[str, dict[str, dict]] = {}  # key -> part -> {awarded, answered, risk}
    pieces: Counter = Counter()
    unmatched = 0
    for res in results:
        key = _key_for(res, keys)
        if key is None:
            unmatched += 1
            continue
        pieces[key] += 1
        for q in res.questions:
            kinds = flag_kinds.get((res.student_id, q.question_id), set())
            answered = bool(q.answer_text.strip()) and "missing_answer" not in kinds
            cur = best.setdefault(key, {})
            if q.question_id not in cur or (answered and not cur[q.question_id]["answered"]):
                cur[q.question_id] = {"awarded": float(q.awarded), "answered": answered,
                                      "risk": part_risk(kinds, q.awarded, q.max_marks, bool(q.answer_text.strip())),
                                      "second": q.second_opinion, "max": float(q.max_marks)}

    rows, diffs = [], []
    seconds: list[tuple[float, float, float, float]] = []  # (scorer, app, instructor, max) where the scorer ran
    totals = {}
    for key in keys:
        got = best.get(key, {})
        t_app = t_inst = 0.0
        for p in parts:
            inst = instructor[key].get(p, 0.0)
            g = got.get(p, {"awarded": 0.0, "answered": False, "risk": "high"})  # student not found: all high
            d = g["awarded"] - inst
            diffs.append((d, g))
            t_app += g["awarded"]
            t_inst += inst
            rows.append({"student": anon[key], "part": p, "awarded": g["awarded"], "instructor": inst,
                         "error": round(d, 2), "answer_found": g["answered"], "risk": g["risk"],
                         "second_opinion": g.get("second")})
            if g.get("second") is not None:
                seconds.append((g["second"], g["awarded"], inst, g["max"]))
        totals[anon[key]] = [round(t_app, 2), round(t_inst, 2)]

    n = len(diffs)
    wrong = [abs(d) >= WRONG - 1e-9 for d, _ in diffs]
    by_level = {}
    for lvl in LEVELS:
        idx = [i for i, (_, g) in enumerate(diffs) if g["risk"] == lvl]
        by_level[lvl] = {"parts": len(idx), "wrong": sum(wrong[i] for i in idx)}
    n_wrong = sum(wrong)
    caught = by_level["high"]["wrong"] + by_level["medium"]["wrong"]
    summary = {
        "students": len(keys),
        "students_not_found": sum(1 for k in keys if k not in best),
        "students_split": sum(1 for k in keys if pieces[k] > 1),
        "results_without_instructor_marks": unmatched,
        "parts": n,
        "mae": round(sum(abs(d) for d, _ in diffs) / n, 3) if n else None,
        "exact": round(sum(abs(d) < 1e-9 for d, _ in diffs) / n, 3) if n else None,
        "within_half": round(sum(abs(d) <= 0.5 + 1e-9 for d, _ in diffs) / n, 3) if n else None,
        "mean_total_error": round(sum(a - b for a, b in totals.values()) / len(totals), 2) if totals else None,
        "total_mae": round(sum(abs(a - b) for a, b in totals.values()) / len(totals), 2) if totals else None,
        "answers_missing": sum(1 for _, g in diffs if not g["answered"]),
        "wrong_by_1_or_more": n_wrong,
        "risk_levels": by_level,
        "wrong_in_high_or_medium": f"{caught} of {n_wrong}",
        "totals_vs_instructor": totals,
        "second_opinion": _second_opinion_summary(seconds),
    }
    return summary, rows


def _second_opinion_summary(seconds: list[tuple[float, float, float, float]]) -> dict | None:
    """The trained scorer against the instructor on the parts it scored, beside the app on the same parts, and
    its disagreement flag (same rule as grader: gap > max(1, 0.3 x max marks)) as a detector of wrong marks."""
    if not seconds:
        return None
    n = len(seconds)
    flagged = [abs(s - a) > max(1.0, 0.3 * m) for s, a, _i, m in seconds]
    wrong = [abs(a - i) >= WRONG - 1e-9 for _s, a, i, _m in seconds]
    return {
        "parts": n,
        "scorer_mae": round(sum(abs(s - i) for s, _a, i, _m in seconds) / n, 3),
        "app_mae_same_parts": round(sum(abs(a - i) for _s, a, i, _m in seconds) / n, 3),
        "scorer_mae_as_fraction_of_max": round(sum(abs(s - i) / m for s, _a, i, m in seconds if m) / n, 3),
        "disagreement_flags": sum(flagged),
        "flags_on_wrong_marks": sum(f and w for f, w in zip(flagged, wrong)),
        "wrong_marks": sum(wrong),
        "wrong_marks_flagged": f"{sum(f and w for f, w in zip(flagged, wrong))} of {sum(wrong)}",
    }


def evaluate_results_file(results_json: str | Path, marks_csv: str | Path) -> tuple[dict, list[dict]]:
    """Load a run's results.json (as the app writes it) and score it; meta (model, timings) is carried over."""
    data = json.loads(Path(results_json).read_text())
    results = [StudentResult.model_validate(r) for r in data["results"]]
    flags = [Flag.model_validate(f) for f in data.get("flags", [])]
    summary, rows = evaluate_run(results, flags, load_instructor_marks(marks_csv))
    meta = data.get("meta", {})
    summary["run"] = {k: meta[k] for k in ("model", "seconds", "pages", "new_replies", "cached_replies") if k in meta}
    return summary, rows
