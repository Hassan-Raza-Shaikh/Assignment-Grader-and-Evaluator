# Real AI341 Assignment 2 scripts: local grader vs reference marks (D14)

Ten real handwritten scripts (137 pages), processed at the owner's request and kept only in `data/`
(git-ignored). Students are anonymised S1..S10 (sorted file-name order); no names, reg numbers or answer
text are stored here. Reader and marker: `qwen3-vl:8b-instruct` via Ollama, all on the laptop.

**Reference marks.** There is no instructor gradebook for this assignment. The reference is Claude marking
every script by hand, blind to the app's marks, against the approved rubric (28 parts, 100 marks). The
course instructor also marks with Claude, which is why this reference was chosen, but it is one marker's
judgement, not the official grade. The rubric was written by Claude from the paper (the paper has no answer
key); the app's own draft is reported in D14.

| Folder | What it is | Part MAE | Exact | Within 0.5 | Mean total error | Total MAE |
|---|---|---|---|---|---|---|
| `heldout_D14` | App as committed in D13 plus dotted labels (fixed after seeing 2 first pages and the paper only). **The held-out figure.** | 0.429 | 72.1% | 84.3% | -8.18 | 8.28 |
| `tuned_D14` | + assembly fixes, echo drop, gap re-read, sideways pages turned upright | 0.269 | 76.1% | 89.6% | -3.02 | 3.67 |
| `tuned2_D14` | + tail re-read (top and bottom half) | 0.254 | 76.8% | 90.4% | -2.62 | 3.38 |
| `tuned3_D14` | + tail re-read top half only, retry for criteria the marker left out, re-read flags kept | 0.222 | 77.1% | 91.8% | -1.12 | 2.17 |

Everything after `heldout_D14` was developed by looking at these same ten scripts, so those rows are
optimistic: they show what the fixes recover here, not how the app will do on new scripts.

- `metrics.json`: part and total error, missing answers, and how many wrong marks each risk level holds.
- `per_part.csv`: one row per student and part (awarded, reference, error, answer found, risk, trained scorer's
  second opinion).
- `metrics.json` → `second_opinion`: the trained scorer against the reference. Held-out run: MAE 1.086 marks a part
  against the app's 0.334 on the same 266 parts; its disagreement flag fired on 75 parts and caught 20 of the 33
  wrong marks (55 false alarms).

Produced by `scripts/evaluate_marking.py --run <run> --marks <reference csv> --out <folder>`.
