# Annotation guide (draft)

For human graders labelling GIKI (or other) answers at criterion level. Fill in
`schemas/annotation_template.csv`, one row per answer × criterion.

## Before you start

1. Use only anonymised submissions (student ids, no names or registration numbers).
2. Use the approved rubric version and write its id in `rubric_version`.
3. Grade without seeing any model prediction.

## For each answer × criterion

1. Read the question, the criterion, and the reference answer if there is one.
2. Find the part of the answer that addresses this criterion. Write the page number and, if you can,
   the region (`x0,y0,x1,y1`) or quote the span in `human_feedback`.
3. Award marks in the allowed steps for this criterion (see D3: quarters of the maximum unless the
   rubric says otherwise).
4. Give full credit for correct alternative methods and equivalent wording.
5. Maths: award method marks even if an earlier arithmetic error carried forward (error propagation).
6. If the answer is unreadable or you are unsure, mark `uncertain` in `human_feedback` rather than guessing.

## Double rating

- A second grader independently re-marks at least ~20% of rows (`second_rater_marks`).
- Report agreement (QWK and exact-match rate) in the data analysis.
- Disagreements of ≥ 1 level are discussed and resolved; set `adjudicated = true` and keep both raw marks.

## Do not

- Change the rubric mid-batch. If it must change, bump `rubric_version` and note which rows used which version.
- Copy model output into labels.
