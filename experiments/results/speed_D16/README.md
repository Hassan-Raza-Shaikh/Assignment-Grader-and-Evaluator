# D16 speed experiment: results

Setup (DECISIONS D16): 3 real Assignment 2 scripts (16 + 13 + 10 = 39 pages, git-ignored), marked from an empty
reply cache with `qwen3-vl:8b-instruct` on Ollama, Apple M1 Pro 32 GB, on mains power, no sleep during any arm
(`pmset` checked). One setting changed per arm. Accuracy is against the blind reference marks for the same 3
students (84 question parts). Produced by `scripts/speed_bench.py`; each arm's folder has `metrics.json`,
`timing.md` (per stage) and `calls.jsonl` (counts and seconds per model call, no text).

## Rule for keeping an option

Fixed before the last two arms (short2, reader4b) were seen: an option is kept only if part MAE <= 0.18 and
exact >= 0.80 (baseline 0.152 / 0.821).

## Results

"Cons." = the cross-student consistency check ran (it adds flags only, never changes marks; about 13 min here).
"Reused" = the arm reused the baseline's page readings, so its time covers marking only.

| Arm | What changed | Cons. | Reused | Minutes | Part MAE | Exact | Within 0.5 | Mean total error | Parts off by >= 1 | Kept? |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | nothing | yes | no | 90.6 | 0.152 | 0.821 | 0.952 | -2.08 | 4 | |
| parallel3 | 3 students at once (private Ollama, 3 slots, 16k context) | yes | no | **67.7** | **0.152** | **0.821** | 0.952 | -2.08 | 4 | **yes** |
| group | one call marks all parts of a problem | yes | yes | 41.6 | 0.193 | 0.810 | 0.940 | -3.58 | 5 | no |
| short | one-sentence reasons | no | yes | 19.2 | 0.223 | 0.798 | 0.917 | -2.75 | 7 | no |
| short2 | two-to-three-sentence reasons | no | yes | 19.8 | 0.223 | 0.798 | 0.917 | -2.75 | 7 | no |
| image1280 | page images 1280 px instead of 1800 | no | no | 71.3 | 0.396 | 0.774 | 0.893 | -9.25 | 9 | no |
| qlist60 | 60 characters per question in the reading prompt | no | no | 86.6 | 0.229 | 0.810 | 0.940 | +0.42 | 5 | no |
| reader4b | pages read by `qwen3-vl:4b-instruct` | no | no | 83.0 | 0.366 | 0.833 | 0.929 | -1.75 | 6 | no |
| fastmode | 3 students at once + one-sentence reasons (opt-in) | yes | no | **53.8** | 0.229 | 0.786 | 0.917 | -2.92 | 7 | opt-in |

Without the consistency check the baseline would take about 77 min (90.6 minus its 795 s of moderation calls).
Against that: image1280 is 8% faster, qlist60 12% slower, reader4b 7% slower.

## What the numbers say

- **Parallel students is the only free speed-up.** Same marks on all 84 parts, 25% less time (90.6 -> 67.7 min;
  139 -> 104 s per page; a 14-page student about 32 -> 24 min). Each call is slower (page reading 56 -> 126 s)
  because three streams share the GPU, but three run at once. It is now the app's default (`scripts/serve.py`).
- **Writing, not reading, is the cost.** Page reading is ~56 s, of which ~26 s is writing ~600 tokens at
  ~22 tok/s; marking a part is ~25 s, of which ~21 s is writing ~500 tokens. Shorter reasons halve marking time
  (2071 -> 1108 s) but change 4 of 84 part marks (MAE 0.152 -> 0.223). One or two-to-three sentences gave identical marks,
  so here any length limit changes those 4 marks, not how short the limit is.
- **Cutting reading input hurts accuracy.** Smaller images lost handwriting detail (MAE more than doubled,
  totals 9 marks low). A shorter question list made the reader lose track of where answers end (10 cut-page
  re-reads instead of 2).
- **The 4B reader is not faster here.** Its prompt reading is quicker (14 vs 29 s per page) but it writes about 1.7 times
  as many tokens per page (1054 vs 608) and needs more re-reads, so pages take about as long and marks are worse
  (part MAE 0.366, students' totals off by 9.75 on average). It also wrote a terminal control character into one
  answer, which crashed the Excel export; that bug is fixed (`export.py` drops such characters, and `run.py` now
  saves `results.json` before the workbook). This arm was scored from its saved results after the fix, with no new
  model calls; its timing is from the original run.
- **Grouped marking saves 12% of marking time** (fewer, longer calls) but loses accuracy (MAE 0.193).
- **Fast mode (both together) is 41% faster than the baseline**: 90.6 -> 53.8 min, 139 -> 83 s per page, a
  14-page student about 32 -> 19 min, at part MAE 0.229 instead of 0.152 (7 parts off by a mark or more instead
  of 4, all 7 rated high or medium risk, so the review screen points at them). It fails the keep rule, so it is
  not the default; an instructor who wants it starts the app with `GRADEAI_SHORT_REASONS=1 python scripts/serve.py`.

## Per page, before and after (this Mac)

| Setting | Minutes for 39 pages | Seconds per page | 14-page student | Part MAE |
|---|---|---|---|---|
| Before (D15 app) | 90.6 | 139 | ~32 min | 0.152 |
| New default: 3 students at once | 67.7 | 104 | ~24 min | 0.152 |
| Opt-in fast mode | 53.8 | 83 | ~19 min | 0.229 |

## GPU estimate (replay benchmark)

`replay_mac.json`: 40 of the baseline's 163 logged calls (up to 10 per stage) replayed on the same Mac with
generated pages, filler text and forced reply lengths. Replayed model time matched the real run: 86.3 min real
-> 86.4 min projected, every stage's ratio within 2% except `grade_retry` (2 calls, 1.18). So a replay is a fair
stand-in for the real calls, and running the same replay on a GPU gives a per-stage speed ratio against this Mac
without any student work leaving the computer. (The first replayed call overlapped a short scoring job on the
same Mac; its time matched the others.)

To measure a GPU: open `notebooks/06_gpu_speed_replay.ipynb` on Colab or Kaggle with a GPU runtime and run all
cells. It installs Ollama, pulls `qwen3-vl:8b-instruct`, replays `baseline/calls.jsonl` and compares with
`replay_mac.json`, writing `replay_<gpu>.json` with the projected marking time on that GPU. No GPU number is
reported here until that run exists.
