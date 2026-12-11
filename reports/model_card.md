# Model card: Classify

Classify has two models with different jobs. Every number below is copied from a results file named next to it.

1. **The trained scorer** (the research contribution): a small text + image network that predicts a score level for
   one answer to one criterion. In the marking app it gives an independent second opinion on every mark.
2. **The marking app's reader and marker**: a local vision-language model, `qwen3-vl:8b-instruct` via Ollama, which
   reads handwriting and proposes the marks (D9). It is a downloaded model, not trained by us.

---

## 1. Trained scorer

| Field | Value |
|---|---|
| Model | `ablation3_attention_fusion_ft_seed0_20261204-083956` (fine-tuned family, D7). This is the one the app loads, because it is the only family whose weights are on the laptop. **Team decision pending** on which family the report calls final: the frozen family (D6) has higher test QWK, the fine-tuned family a much better rejection operating point (see below). |
| Intended use | Second opinion on an answer's mark, flagging large disagreements for instructor review. |
| Out-of-scope use | Marking on its own; reading handwriting (it takes typed text plus an optional image crop); any decision without instructor review. |
| Training data | SAF Communication Networks (CC-BY-4.0) and Mohler 2011 Data Structures (CC-BY-4.0): university CS short answers with human scores (`docs/data/data_inventory.md`). The image input was trained on 600 **synthetic** rendered crops of real answers. |
| Dataset size and splits | 4,279 answers, 88 questions, split by question (no question in two splits): train 3,014, val 628, test 637. Locked shifted set: 975 answers to 22 questions never seen in training. |
| Architecture and size | MiniLM text encoder (question, criterion, answer) + MobileNetV3-Small image encoder + attention fusion + ordinal score head; 24,668,133 parameters, 94.26 MB. |
| Training | Encoders trained end to end on the Apple GPU (backbone lr 2e-5, fusion/head lr 1e-3), 10 epochs, batch 16, early stopping on validation QWK (patience 3); 3 seeds per configuration (`configs/finetune_base.yaml`, `configs/experiments/finetune/*_ft.yaml`, D7). |
| In-distribution test (mean ± std, 3 seeds) | QWK 0.1526 ± 0.0167, MAE 0.6103 ± 0.0691 levels, macro-F1 0.2349 ± 0.0201 (`experiments/results/summary/finetune/ablations_formatted.csv`). Frozen family's best for comparison: text + image QWK 0.1941 ± 0.0535 (`summary/ablations_formatted.csv`). |
| Shifted set | Evaluated twice, which must be disclosed (D8): frozen final model QWK 0.1711, high-cost recall 0.9451 (`summary/trust_summary.json`); fine-tuned final model QWK 0.4568, high-cost recall 0.9505 (`summary/finetune/trust_summary.json`). The higher shifted than in-distribution QWK is **not** evidence of robustness: validation is also far above test, mostly because questions differ in average mark (`reports/split_gap_analysis.md`). |
| Calibration and rejection | Temperature T = 3.0616: validation ECE 0.257 → 0.0937. Rejection threshold 0.6007: validation coverage 0.3291 at risk 0.1492 (frozen family: coverage 0.1338 at risk 0.4286). |
| Robustness (test QWK) | clean 0.1351; OCR-style noise 0.1102; answer cut to half 0.0510; blur 0.1267; JPEG 0.1288; image removed 0.1274 (`summary/finetune/robustness.csv`). Truncation hurts most. |
| Efficiency | INT8 dynamic quantization: 94.26 → 60.58 MB, CPU median latency 135.4 → 146.9 ms (slower on this machine), test QWK 0.1351 → 0.1539 (`summary/finetune/quantization_comparison.json`). Distilled TinyBERT student: 56.00 MB, 13.84 ms, test QWK 0.0439. |
| On real handwritten scripts | As the app's second opinion on 10 real Assignment 2 scripts (held-out run, text as read by the VLM): MAE 1.086 marks a part against the VLM's 0.334 on the same 266 parts; its disagreement flag fired on 75 parts, 20 of them wrong marks, catching 20 of the 33 wrong marks (`summary/real_a2/heldout_D14/metrics.json`). |
| Known limitations | Weak within-question ranking (QWK around 0.15 on test); keyword overlap fools it (a wrong answer using the reference's words scores high); synthetic image training; trained on two CS courses only. |
| Failure cases | `reports/failure_cases.md` (cases 1-6). |

## 2. Marking app: reader and marker

| Field | Value |
|---|---|
| Model | `qwen3-vl:8b-instruct` (Qwen3-VL 8B, instruct tag), run locally through Ollama; never a cloud service (`marking/llm.py` refuses non-local endpoints). |
| Intended use | Read handwritten or typed scripts page by page, propose a mark per rubric criterion with a reason and a quoted piece of evidence, for an instructor who reviews every flagged mark. |
| Out-of-scope use | Final grades without review; papers whose answers are mainly diagrams or sketches; scripts in languages other than English. |
| Real-script accuracy | 6 AI341 Assignment 1 scripts against the instructor's marks: part MAE 0.443, totals 2.75 marks low on average (fresh run, tuned on these scripts; `summary/real_a1/metrics.json`, `grader_fresh_D13`). 10 Assignment 2 scripts against a blind reference marker (Claude): **held-out** part MAE 0.429, 72.1% exact, totals 8.18 low; after fixes tuned on the same scripts, part MAE 0.222, totals 1.12 low (`summary/real_a2/`). |
| Review support | Each mark gets a risk level. Held-out A2 run: no part rated "none" (126 parts) was wrong; 38 of the 43 parts wrong by 1 mark or more were rated high or medium. |
| Speed | About 2 minutes a page uncached on a 32 GB M1 Pro (held-out A2 run: 137 pages in 4 h 32 min). |
| Known limitations | Skips writing at the top of a page or column (partly recovered by half-page re-reads, D14); misreads digits inside worked sums; splits tables; barely reads sketches; sometimes credits work that is not in the text; a reference marker is not an official grade. |
| Privacy | Student scripts and marks stay in git-ignored `data/` on the instructor's computer; committed results use S1, S2, … only. |

## Human oversight

Every mark is shown with its reason, evidence and risk level and can be changed with a reason, which is logged.
Flagged and high-risk marks must be reviewed before marks or feedback are released. Students whose pages could
not be read are marked incomplete and get no feedback PDF until fixed.
