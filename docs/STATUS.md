# Project status and roadmap

**Today's plan date:** 1 Dec 2026 · **Deadline:** 18 Dec 2026 (17 days left at scaffold time)

Update this file at the end of every working session. Tick items, add a session log line, and move the
"Next up" pointer. Items are ordered by the critical path (spec §19.1): data → baseline → experiments
→ trust analysis → demo → report. Do not polish the app while the baseline is missing.

## Next up

→ **Phase 7: Technical report (≤ 12 pages), model card, clean-clone reproducibility check, and viva prep.** All local training, 3-seed ablations, INT8 quantization, TinyBERT distillation, calibration/robustness, and single-shot locked shifted evaluation are complete.

## Open questions for the team (blocking or near-blocking)

- [ ] **Team members and roles.** Needed for the contribution statement and to split work.
- [ ] **Official AI341 brief PDF.** Add it to `docs/` so targets and wording can be checked against the source.
- [ ] **GIKI student data permission.** Can we get anonymised, instructor-graded submissions? Who approves?
      If not by ~5 Dec, rely on public datasets and say so in the report.
- [ ] **Public dataset licences.** Verify each candidate in [data/data_inventory.md](data/data_inventory.md) before use.
- [ ] **High-cost errors.** Agree with an instructor what counts as a costly grading error
      (proposal in [requirements_spec.md](requirements_spec.md)).
- [ ] **LLM access.** Which LLM (if any) is available for rubric drafting and feedback? The core
      experiments must not depend on it.

## Phase 0: Foundation (30 Nov – 1 Dec)

- [x] Repository scaffold, handoff docs, package layout
- [x] Metrics, seeding, leakage-safe group split, shifted-set lock (with tests)
- [~] Python environment working on laptop + `requirements.lock.txt` generated (`pytest` 13/13 passing); Colab check still pending
- [x] Requirements spec first draft ([requirements_spec.md](requirements_spec.md)) — ready for team/instructor confirmation of open items above

## Phase 1: Data (1 – 5 Dec) · critical path

- [x] Choose training/validation datasets and the shifted set (see [data/data_inventory.md](data/data_inventory.md))
- [x] Download, verify licences, record versions/checksums in the inventory
- [x] Loader that maps each source into the common schema ([data/dataset_schema.md](data/dataset_schema.md))
- [x] Decide score levels per criterion (DECISIONS.md D3) and convert labels
- [x] Group split (by question) → `data/splits/`; shifted set → `data/shifted_test/` and locked
- [x] Exploratory data analysis notebook: label distribution, answer lengths, per-question counts
- [ ] (If permitted) annotate GIKI examples following [data/annotation_guide.md](data/annotation_guide.md); double-rate a subset

## Phase 2: Baseline (5 – 7 Dec) · critical path

- [x] `models/text_encoder.py` (MiniLM) + `models/scoring_head.py` (ordinal head) + `models/grader.py`
- [x] `training/train.py` loop with early stopping on validation + `training/losses.py`
- [x] `scripts/train.py` / `scripts/evaluate.py` write results to `experiments/results/<run_id>/`
- [x] Baseline in-distribution metrics (3 seeds, D6 siamese frozen backbone): `baseline_minilm` `qwk=0.1431 ± 0.0259`, `macro_f1=0.1974 ± 0.0205`, `mae=0.5424 ± 0.0118`, `ece=0.0684 ± 0.0224` (see `experiments/results/summary/ablations_formatted.csv`)
- [x] Latency + parameter count measured (`23,108,229` total params, `88.19 MB`, `61.57 ± 4.93 ms` CPU median latency across 3 seeds)

## Phase 3: Multimodal + verifiers (8 – 10 Dec)

- [x] `models/visual_encoder.py` (MobileNetV3-Small features) + concat & attention `models/fusion.py` + multimodal `models/grader.py` (~24.0M total params ≤ 25M)
- [x] Image crops for a selected subset (600 synthetic rendered crops in `data/crops/rendered/` + sample diagrams in `sample_data/crops/`, documented in `docs/data/data_inventory.md`)
- [x] `grading/math_verifier.py` (SymPy equivalence + numeric tolerance + parse-error review flag)
- [x] `grading/code_runner.py` (Docker sandbox, `--network none`, resource limits, timeout)

## Phase 4: Experiments (11 – 12 Dec)

- [x] `scripts/run_ablations.py` (orchestrates baseline + 4 ablations × 3 seeds and aggregates mean ± std into `summary/ablations.csv`)
- [x] Efficiency 1 code: dynamic INT8 quantization (`optimize/quantize.py`)
- [x] Efficiency 2 code: knowledge distillation into TinyBERT student (`optimize/distill.py` + `configs/experiments/distill_tinybert.yaml`)
- [x] Pareto plot utility (`optimize/pareto.py`) + Colab notebook (`notebooks/03_ablations_and_efficiency.ipynb`)
- [x] Run ablations 1–4 (× 3 seeds) + INT8 + distillation locally on CPU (D6 feature caching) and save `summary/ablations.csv` & `pareto_tradeoff.png` (winning teacher: `ablation2_text_image_seed1_20261203-032721`, `val_qwk=0.1941`, `test_qwk=0.1495`; INT8 `60.18 MB` / `46.90 ms` / `qwk=0.2073`; distilled TinyBERT `56.00 MB` / `38.69 ms` / `qwk=0.1025`)

## Phase 5: Trust and robustness (13 – 14 Dec)

- [x] Temperature scaling (`T=3.2038`, val ECE `0.2640 -> 0.0603`), reliability diagram & ECE (`summary/reliability_diagram.png`)
- [x] Rejection threshold (`threshold=0.6422`, val coverage `0.1338`, val risk `0.4286`) & risk–coverage curve (`summary/risk_coverage.png`)
- [x] Perturbation suite (`summary/robustness.csv`): `clean=0.1495`, `ocr_noise(0.08)=0.1103`, `truncation(0.5)=0.1011`, `blur(2.0)=0.1271`, `jpeg(15)=0.1495`, `modality_removal(1.0)=0.1358`
- [x] Shifted test evaluation (**once**) with `ablation2_text_image_seed1_20261203-032721` (`shifted qwk=0.1711`, `macro_f1=0.2631`, `mae=0.6902`, `ece_after_T=0.0724`, `high_cost_recall=0.9451`)
- [x] Token attribution (`explain/token_attribution.py`) + Grad-CAM (`explain/gradcam.py`, `summary/gradcam_example.png`)
- [x] Six concrete failure cases documented in `reports/failure_cases.md`

## Phase 6: Prototype (15 – 16 Dec)

- [x] PDF extraction + segmentation on typed PDFs (`documents/{pdf_extract,ocr,assignment_parser,segmentation}.py`; handwriting/OCR flags for review)
- [x] Rubric editor + mandatory approval (`grading/rubric_generator.py` + `app/pages/2_Rubric_Approval.py`)
- [x] Batch grading (`grading/engine.py`, `grading/feedback.py`) + review queue + instructor overrides with SQLite audit trail (`db/models.py`, `app/pages/3_4`)
- [x] Excel marksheet + feedback PDF export + class analytics (`reporting/{marksheet,feedback_pdf,analytics}.py`, `app/pages/5_Results_and_Exports.py`)
- [x] Synthetic demo files (`sample_data/`) + end-to-end tests (`tests/test_pipeline_and_reporting.py`)

## Phase 7: Submission (17 – 18 Dec)

- [ ] IEEE report (≤ 12 pages)
- [ ] Model card
- [ ] Reproducibility check from a clean clone
- [ ] Contribution statement, AI-usage disclosure, viva prep

## Session log

| Date | Who | What changed |
|---|---|---|
| 2026-12-01 | Scaffold (Claude Code) | Created repo structure, handoff docs, metrics/splits/seed utilities with tests. No data or models yet. |
| 2026-12-01 | Part 0 (Antigravity) | Created `branch1`, generated `docs/GradeAI_Part_by_Part_Plan.pdf`, installed `gradeai` (`-e .`) and remaining `requirements.txt` packages, added NumPy fallback in `metrics.py` for Windows DLL blocks, generated `requirements.lock.txt`, verified `pytest` (13/13 passed). |
| 2026-12-01 | Part 1 (Antigravity) | Downloaded CC-BY-4.0 SAF + Mohler2011 datasets into `data/raw/`, implemented `src/gradeai/data/sources/{saf,mohler}.py` and `scripts/prepare_data.py`, generated `examples.parquet` (4,279 rows, 88 questions), `split_seed0.csv`, locked `shifted_test.parquet` (975 rows, 22 unseen questions), created `notebooks/01_data_analysis.ipynb` + `experiments/results/summary/eda_distributions.png`, accepted D3/D4, added `tests/test_data_schema.py`. |
| 2026-12-01 | Part 2 (Antigravity) | Implemented `GradingDataset`/`GradingCollator`, `TextEncoder`, `OrdinalHead`/`RegressionHead`, `GraderModel`, `losses.py`, `latency.py`, `training/train.py`, `scripts/{train,evaluate}.py`, `notebooks/02_baseline_training.ipynb`, `tests/test_baseline_model.py` (18/18 passing). Measured baseline size (22,763,141 params) and CPU latency (46.79 ms median, 51.25 ms p95). Full 3-seed training awaiting GPU/CPU run. |
| 2026-12-01 | Part 3 (Antigravity) | Implemented `VisualEncoder` (MobileNetV3-Small features), `ConcatFusion` & `AttentionFusion` with `no_image_emb`, multimodal `GraderModel`/`GradingDataset`, `scripts/prepare_multimodal_subset.py` (600 rendered crops + sample diagrams), SymPy `math_verifier.py`, Docker `code_runner.py`, and `tests/test_multimodal_and_verifiers.py`. |
| 2026-12-01 | Part 4 (Antigravity) | Implemented `optimize/quantize.py` (dynamic INT8), `optimize/distill.py` + `configs/experiments/distill_tinybert.yaml`, `optimize/pareto.py`, `scripts/run_ablations.py`, `notebooks/03_ablations_and_efficiency.ipynb`, and `tests/test_optimize_and_ablations.py`. |
| 2026-12-01 | Part 5 (Antigravity) | Implemented `evaluation/calibration.py` (Temperature Scaling, high-cost recall, reliability & risk-coverage plots), `grading/review_policy.py`, `evaluation/robustness.py`, `explain/token_attribution.py` (Captum), `explain/gradcam.py`, `notebooks/04_trust_and_shifted_eval.ipynb`, `reports/failure_cases.md` template, and `tests/test_trust_and_explain.py`. |
| 2026-12-01 | Part 6 (Antigravity) | Implemented `documents/{pdf_extract,ocr,assignment_parser,segmentation}.py`, `grading/{engine,rubric_generator,feedback}.py`, `db/models.py`, `reporting/{marksheet,feedback_pdf,analytics}.py`, 5-page Streamlit prototype (`app/`), synthetic demo PDFs (`sample_data/`), and `tests/test_pipeline_and_reporting.py`. |
| 2026-12-02 | Baseline Seed 0 (Antigravity) | Added `torchvision` fallback guard in `src/gradeai/__init__.py` and `--download` in `scripts/prepare_data.py`; trained `baseline_minilm` seed 0 locally on CPU (`baseline_minilm_seed0_20261202-063415`, 33,447s, best epoch 5) and evaluated on `test` (`qwk=0.0749`, `macro_f1=0.1901`, `mae=0.5034`, `ece=0.1396`, `67.12 ms` CPU median latency). |
| 2026-12-03 | Phases 2, 4, 5 Complete (Antigravity) | Implemented D6 Siamese frozen-encoder feature caching (`encoding_mode: siamese`), restored `torch==2.13.0+cpu` + pure-PIL MobileNetV3 preprocessing, and completed all 15 ablation/baseline runs (5 models × 3 seeds), INT8 quantization, TinyBERT distillation, Pareto plot, Temperature Scaling (`T=3.2038`), perturbation robustness suite, Grad-CAM/Captum example, 6 failure cases in `reports/failure_cases.md`, and single-shot locked `shifted` evaluation (`shifted qwk=0.1711`, `high_cost_recall=0.9451`). |
