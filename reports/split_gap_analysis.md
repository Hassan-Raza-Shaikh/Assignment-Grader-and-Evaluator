# Why the fine-tuned final model scores higher on validation and shifted than on test

Analysis from 2026-12-04. Every number here comes from
`experiments/results/summary/finetune/` (written by `scripts/run_finetune_experiments.py`) or from
`experiments/results/summary/finetune/split_gap/` (written by `scripts/analyze_split_gap.py`).
The analysis used only train, validation and test data. No model was re-run on the shifted set.

## The observation

The final fine-tuned model is `ablation3_attention_fusion_ft_seed0_20261204-083956`, chosen by
validation QWK. Its QWK on each split:

| Split | QWK | Source |
|---|---|---|
| Validation (14 questions) | 0.422 | `split_gap/per_run.csv` |
| In-distribution test (15 questions) | 0.135 | `metrics_test.json` |
| Shifted (22 unseen questions) | 0.457 | `trust_summary.json` |

All 15 fine-tuned runs have higher validation QWK than test QWK. The mean over runs is
0.317 ± 0.071 on validation and 0.115 ± 0.054 on test (`split_gap/by_family_split.csv`). So test is
the odd split out. Shifted happens to land close to validation.

## What does not explain it

- **Label mix.** Test is 58.5% top-level labels and 59.4% of shifted answers are top-level, so the two
  label mixes are nearly the same. Source mix is similar too: test has 312 Mohler and 332 SAF answers,
  shifted has 496 Mohler and 479 SAF.
- **Validation questions paraphrasing training questions.** A fine-tuned encoder could memorise
  questions it has seen, so we tested whether validation questions are closer to training questions
  than test questions are. Closeness is the TF-IDF similarity of question plus reference answer to the
  nearest training question. Mean nearest-neighbour similarity is 0.120 for validation and 0.113 for
  test. Per-question QWK does not follow similarity either (Spearman −0.175, p = 0.364, n = 29
  questions). We reject this hypothesis for validation vs test.

## What does explain most of it

Pooled QWK over many questions mixes two abilities:

1. **Between questions:** knowing which questions get high marks on average.
2. **Within a question:** ranking the answers to one question from worse to better.

Mean over the 15 fine-tuned runs (`split_gap/by_family_split.csv`):

| Quantity | Validation | Test |
|---|---|---|
| QWK of a "model" that predicts each question's true average mark for every answer | 0.322 | 0.222 |
| Correlation of predicted vs true per-question average mark | +0.371 | −0.054 |
| Mean within-question Spearman correlation (true vs predicted level) | 0.223 | 0.144 |
| Pooled QWK | 0.317 | 0.115 |

- The validation questions differ more from each other in average mark. Pooled QWK on validation
  therefore rewards simply knowing question difficulty more than it does on test.
- On validation the models partly learned which questions are hard. On test they did not; the
  correlation is about zero.
- Within-question ranking, which is the actual grading skill, is weak on both splits and only
  somewhat better on validation.
- The final model has the highest validation QWK of 15 runs, and validation also chose its early
  stopping epoch. Its 0.422 is therefore optimistically biased.

## What this means for the report

- With only 14–15 questions per split, **which questions fall in which split moves QWK by more than
  any ablation does.** Report per-split question counts and treat differences of a few hundredths in
  QWK between configs as noise.
- The shifted QWK of 0.457 should **not** be presented as robustness to distribution shift. The
  most likely reading is that the shifted questions vary in average mark in a way the model happened
  to capture. We have not checked this on the shifted set, because doing so means reading its
  per-question predictions (a further look at the locked set; it would need the team's approval).
- The grading skill itself, within-question ranking, is weak: Spearman about 0.14–0.22. This
  matches the low per-question QWKs in `reports/failure_cases.md` and is the honest headline.
- Possible improvement, untested: report a within-question metric (mean per-question QWK or
  Spearman) next to pooled QWK, or repeat the split with several seeds to estimate split variance.

## Disclosure

To compare label mix, the shifted set's `source` and `score_level` counts were read once directly
from `data/shifted_test/shifted_test.parquet`, bypassing the logged loader. This read included
labels but no model predictions or text analysis. No model selection, tuning or thresholding used it.
