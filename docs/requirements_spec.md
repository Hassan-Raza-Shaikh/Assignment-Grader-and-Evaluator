# Requirements specification (Deliverable 1) · DRAFT

> Draft skeleton. All targets are **proposed** until validated against the chosen data. Justify any
> change from the course reference targets in writing here.

## 1. Decision supported

Classify helps a university instructor assign criterion-level marks to student answers. It proposes
marks with evidence and confidence; the instructor approves or overrides. It does not finalise marks on
its own.

## 2. Stakeholders

| Stakeholder | What they need | What hurts them most |
|---|---|---|
| Instructor | Consistent marks, less time, evidence, easy overrides | Confidently wrong marks that slip past review |
| Student | Fair marks, understandable deductions | Losing marks for a correct but unusual answer |
| Department | Auditability, privacy, consistent records | Unreviewable automated decisions; data leaks |
| Operator | Runs on modest hardware, predictable jobs | Heavy models, crashing OCR, unsafe code execution |

## 3. Ranked targets (proposed)

| # | Requirement | Metric | Proposed target | Course reference |
|---|---|---|---|---|
| 1 | Human–AI agreement | QWK on in-dist test; MAE in marks | QWK ≥ 0.75 | — |
| 2 | Shift robustness | QWK and macro-F1 on shifted test | macro-F1 ≥ 0.75 (classification formulation, D3) | macro-F1 ≥ 0.75 |
| 3 | High-cost error detection | Recall of high-cost cases into review | ≥ 0.90 | macro recall ≥ 0.90 |
| 4 | Calibration | ECE (top-label, 15 bins) after temperature scaling | ≤ 0.10 | ECE ≤ 0.10 |
| 5 | Model size | Trainable + frozen parameters | ≤ 25M | ≤ 25M |
| 6 | Latency | ms per answer × criterion (D5) | ≤ 100 ms CPU | ≤ 100 ms |
| 7 | Review workload | Fraction of answers auto-accepted at the chosen threshold | report; aim ≥ 60% | — |
| 8 | Grounded explanations | % of audited explanations whose cited evidence supports the mark | report on ≥ 30 audited cases | — |

### Proposed definition of a high-cost error (to confirm with an instructor)

- Awarding ≥ 50% of a criterion's marks when the human gave 0 ("false credit"), or
- awarding 0 when the human gave ≥ 50% ("false zero"), or
- any absolute error ≥ 2 score levels.

These should land in the review queue. Requirement 3 measures how many of them do.

## 4. Conflicts between targets

- Rejection threshold: more conservative → fewer accepted errors (#3) but more instructor work (#7).
- Encoder size: larger may raise agreement (#1) but breaks size/latency (#5, #6).
- Visual input: may help diagrams but costs latency and preprocessing; may not help text answers.
- Generous partial credit vs. agreement on ambiguous rubrics.
- OCR coverage vs. OCR error propagation.

The report must state the chosen operating point and why, not claim every target was met.

## 5. Out of scope (semester version)

- Autonomous final grading without instructor approval.
- Arbitrary diagrams and unconstrained handwriting (supported subsets are listed in the model card).
- General code understanding beyond sandboxed tests + rubric criteria.
- Student identity from handwriting or faces (roster / filename mapping only).
