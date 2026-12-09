# Real AI341 Assignment 1 scripts: local grader vs instructor

Six real handwritten scripts (59 pages), used with the owner's permission and kept only in `data/` (git-ignored).
Students are anonymised S1..S6; no names, reg numbers or answer text are stored here.

- `metrics.json`: per-part and total accuracy against the instructor's marks for (a) Claude marking by hand
  (not blind: the instructor's feedback was seen first), (b) the local grader as run
  (`qwen3-vl:8b-instruct`, 2 h 4 min), (c) the same page readings replayed through the fixed label code, and (d) that plus marking empty parts
  against their whole problem (D12 items 4-6). (c) and (d) were developed on these same scripts, so they are optimistic.
- `per_part.csv`: one row per source, student and part (awarded, instructor, answer found or not).

Content marks only (/79); the 21 presentation marks in the gradebook are not part of the rubric.
Produced by scratch scripts that read the gradebook and the run's `results.json`; see D12 in `docs/DECISIONS.md`.
