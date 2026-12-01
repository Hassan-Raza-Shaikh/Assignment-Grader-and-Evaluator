# Project status and roadmap

**Today's plan date:** 1 Dec 2026 · **Deadline:** 18 Dec 2026 (17 days left at scaffold time)

Update this file at the end of every working session. Tick items, add a session log line, and move the
"Next up" pointer. Items are ordered by the critical path (spec §19.1): data → baseline → experiments
→ trust analysis → demo → report. Do not polish the app while the baseline is missing.

## Next up

→ **Phase 0, open questions.** Then Phase 1: pick datasets and write the loader.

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
- [ ] Python environment working on one laptop + Colab; `requirements.lock.txt` committed
- [ ] Requirements spec first draft ([requirements_spec.md](requirements_spec.md))

## Phase 1: Data (1 – 5 Dec) · critical path

- [ ] Choose training/validation datasets and the shifted set (see [data/data_inventory.md](data/data_inventory.md))
- [ ] Download, verify licences, record versions/checksums in the inventory
- [ ] Loader that maps each source into the common schema ([data/dataset_schema.md](data/dataset_schema.md))
- [ ] Decide score levels per criterion (DECISIONS.md D3) and convert labels
- [ ] Group split (by question) → `data/splits/`; shifted set → `data/shifted_test/` and locked
- [ ] Exploratory data analysis notebook: label distribution, answer lengths, per-question counts
- [ ] (If permitted) annotate GIKI examples following [data/annotation_guide.md](data/annotation_guide.md); double-rate a subset

## Phase 2: Baseline (5 – 7 Dec) · critical path

- [ ] `models/text_encoder.py` (MiniLM) + `models/scoring_head.py` (ordinal head)
- [ ] `training/train.py` loop with early stopping on validation
- [ ] `scripts/train.py` / `scripts/evaluate.py` write results to `experiments/results/<run_id>/`
- [ ] Baseline in-distribution metrics (QWK, MAE, macro-F1, ECE), 3 seeds
- [ ] Latency + parameter count measured (`evaluation/latency.py`)

## Phase 3: Multimodal + verifiers (8 – 10 Dec)

- [ ] `models/visual_encoder.py` (MobileNetV3-Small) + concat `models/fusion.py`
- [ ] Image crops for a selected subset (diagrams/handwritten maths); document which subset
- [ ] `grading/math_verifier.py` (SymPy equivalence for final answers)
- [ ] `grading/code_runner.py` (Docker sandbox, instructor test cases)

## Phase 4: Experiments (11 – 12 Dec)

- [ ] Ablation 1: TinyBERT vs MiniLM
- [ ] Ablation 2: text-only vs text+image
- [ ] Ablation 3: concat vs attention fusion
- [ ] Ablation 4: standard vs weighted loss
- [ ] Efficiency 1: dynamic INT8 quantization
- [ ] Efficiency 2: knowledge distillation into a smaller student
- [ ] Pareto plot (quality vs latency/size) → `experiments/results/summary/`

## Phase 5: Trust and robustness (13 – 14 Dec)

- [ ] Temperature scaling on validation; reliability diagram; ECE before/after
- [ ] Rejection threshold from validation; risk–coverage curve
- [ ] Perturbation suite: OCR noise, paraphrase, truncation, blur/compression, modality removal
- [ ] Shifted test evaluation (**once**) with the final chosen model
- [ ] Token attribution + Grad-CAM examples
- [ ] Five failure cases documented in `reports/failure_cases.md`

## Phase 6: Prototype (15 – 16 Dec)

- [ ] PDF extraction + segmentation on typed PDFs (handwriting: best effort, flagged for review)
- [ ] Rubric editor + approval in the Streamlit app
- [ ] Batch grading with confidence + review queue + instructor overrides (audit trail)
- [ ] Excel marksheet + feedback PDF export

## Phase 7: Submission (17 – 18 Dec)

- [ ] IEEE report (≤ 12 pages)
- [ ] Model card
- [ ] Reproducibility check from a clean clone
- [ ] Contribution statement, AI-usage disclosure, viva prep

## Session log

| Date | Who | What changed |
|---|---|---|
| 2026-12-01 | Scaffold (Claude Code) | Created repo structure, handoff docs, metrics/splits/seed utilities with tests. No data or models yet. |
