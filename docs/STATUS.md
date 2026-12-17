# Project status and roadmap

**Today's plan date:** 1 Dec 2026 · **Deadline:** 18 Dec 2026 (17 days left at scaffold time)

Update this file at the end of every working session. Tick items, add a session log line, and move the
"Next up" pointer. Items are ordered by the critical path (spec §19.1): data → baseline → experiments
→ trust analysis → demo → report. Do not polish the app while the baseline is missing.

## Next up

→ **Phase 7: write up the real-script results (D12-D14) in the report and model card.** The held-out test is done (D14): 10 real Assignment 2 scripts, reference marks by Claude (blind). Held-out: part MAE 0.429, totals 8.18 marks low. After fixes tuned on the same scripts: part MAE 0.222, totals 1.12 low (optimistic). Quote the held-out row for unseen scripts. A fresh, never-seen batch would be needed for an honest figure on the tuned app.

→ **Phase 7: Technical report (≤ 12 pages), model card, clean-clone reproducibility check, and viva prep.** All local training, 3-seed ablations, INT8 quantization, TinyBERT distillation, calibration/robustness, and single-shot locked shifted evaluation are complete.

Before writing the report, the team must decide two things from the 2026-12-04 fine-tuned results (`experiments/results/summary/finetune/`):
1. **Which family is the reported final model.** Fine-tuning (D7) did *not* beat the frozen family (D6) on in-distribution test QWK (best fine-tuned `ablation3_attention_fusion_ft` `0.1526 ± 0.0167` vs frozen `ablation2_text_image` `0.1941 ± 0.0535`), but it gave a far better rejection operating point (val coverage `0.329` at risk `0.149` vs `0.134` at risk `0.429`). The app currently defaults to the fine-tuned model because it is the only one whose weights are on this Mac.
2. **The shifted QWK (`0.4568`) is not evidence of robustness.** Analysis in [../reports/split_gap_analysis.md](../reports/split_gap_analysis.md) (data: `summary/finetune/split_gap/`): validation is also far above test for every fine-tuned run (`0.317 ± 0.071` vs `0.115 ± 0.054`). Label mix and question similarity to train do not explain it. Most of the gap is between-question: validation questions differ more in average mark (question-mean oracle QWK `0.322` vs `0.222`), and the models track question difficulty on val (`r=+0.371`) but not on test (`r=−0.054`). Within-question ranking is weak on both (`0.223` / `0.144`). Checking this on the shifted set would mean reading its per-question predictions, a further look that needs team approval.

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
- [x] Fine-tuned family (D7, Apple GPU/MPS): baseline + 4 ablations × 3 seeds, test QWK mean ± std: `baseline_minilm_ft 0.0498 ± 0.0352`, `ablation1_tinybert_ft 0.1093 ± 0.0667`, `ablation2_text_image_ft 0.1394 ± 0.0335`, `ablation3_attention_fusion_ft 0.1526 ± 0.0167`, `ablation4_weighted_loss_ft 0.1249 ± 0.0598` (`summary/finetune/ablations_formatted.csv`). Teacher by val QWK: `ablation3_attention_fusion_ft_seed0_20261204-083956`. INT8: `94.26 → 60.58 MB` (−35.7%), CPU median latency `135.4 → 146.9 ms` (0.92×, i.e. slower), test QWK `0.1351 → 0.1539`. Distilled TinyBERT: `56.00 MB`, `13.84 ms`, test QWK `0.0439`. Pareto plot `summary/finetune/pareto_tradeoff.png`.

## Phase 5: Trust and robustness (13 – 14 Dec)

- [x] Temperature scaling (`T=3.2038`, val ECE `0.2640 -> 0.0603`), reliability diagram & ECE (`summary/reliability_diagram.png`)
- [x] Rejection threshold (`threshold=0.6422`, val coverage `0.1338`, val risk `0.4286`) & risk–coverage curve (`summary/risk_coverage.png`)
- [x] Perturbation suite (`summary/robustness.csv`): `clean=0.1495`, `ocr_noise(0.08)=0.1103`, `truncation(0.5)=0.1011`, `blur(2.0)=0.1271`, `jpeg(15)=0.1495`, `modality_removal(1.0)=0.1358`
- [x] Shifted test evaluation (**once**) with `ablation2_text_image_seed1_20261203-032721` (`shifted qwk=0.1711`, `macro_f1=0.2631`, `mae=0.6902`, `ece_after_T=0.0724`, `high_cost_recall=0.9451`)
- [x] Token attribution (`explain/token_attribution.py`) + Grad-CAM (`explain/gradcam.py`, `summary/gradcam_example.png`)
- [x] Six concrete failure cases documented in `reports/failure_cases.md`
- [x] Fine-tuned family trust analysis (`summary/finetune/`): `T=3.0616`, val ECE `0.257 → 0.0937`; threshold `0.6007` (val coverage `0.3291`, risk `0.1492`); robustness on test: `clean=0.1351`, `ocr_noise(0.08)=0.1102`, `truncation(0.5)=0.0510`, `blur(2.0)=0.1267`, `jpeg(15)=0.1288`, `modality_removal(1.0)=0.1274`
- [x] Shifted evaluation, **second look** (D8, user-approved, must be disclosed in the report), final fine-tuned model only: `shifted qwk=0.4568`, `macro_f1=0.2906`, `mae=0.6205`, `ece_after_T=0.1215`, `high_cost_recall=0.9505` (`summary/finetune/trust_summary.json`). Unexplained gap vs in-distribution test (see Next up)

## Phase 6: Prototype (15 – 16 Dec)

- [x] PDF extraction + segmentation on typed PDFs (`documents/{pdf_extract,ocr,assignment_parser,segmentation}.py`; handwriting/OCR flags for review)
- [x] Rubric editor + mandatory approval (`grading/rubric_generator.py` + `app/pages/2_Rubric_Approval.py`)
- [x] Batch grading (`grading/engine.py`, `grading/feedback.py`) + review queue + instructor overrides with SQLite audit trail (`db/models.py`, `app/pages/3_4`)
- [x] Excel marksheet + feedback PDF export + class analytics (`reporting/{marksheet,feedback_pdf,analytics}.py`, `app/pages/5_Results_and_Exports.py`)
- [x] Synthetic demo files (`sample_data/`) + end-to-end tests (`tests/test_pipeline_and_reporting.py`)

## Phase 6b: Handwritten marking app (D9, 7 – 8 Dec)

- [x] Local VLM marking pipeline (`src/gradeai/marking/`): folder intake with nested subfolders (each PDF = one student, loose images in one folder = one student), page rendering, per-page handwriting transcription, per-part rubric grading with reason + evidence quote, disk cache, flags (illegible, missing, low confidence, model disagreement, near-duplicate, cross-student inconsistency, unmapped text, identity)
- [x] Rubric drafting from the question paper (+ optional key) by the VLM; instructor edits and approves before grading
- [x] Trained scorer (fine-tuned final model) re-scores each part as a second opinion and flags large gaps
- [x] Excel export: Marks, Deductions (per student × part × criterion: max, awarded, lost, reason, evidence), Answers, Flags, Rubric
- [x] Streamlit app (`webapp/app.py`): Rubric → Submissions → Grade → Review & export; instructor mark changes need a reason, are logged in `results.json` `overrides`, and rewrite the Excel file (checked in the browser 2026-12-08)
- [x] Local-only guard: `marking/llm.py` refuses any non-localhost model endpoint
- [x] Synthetic comparison batch (`scripts/make_sample_batch.py`, 4 students, 8 pages, 16 parts) and `scripts/compare_vlms.py` → `experiments/results/summary/vlm_comparison/samples.csv`
- [x] Messy-folder batch (`scripts/make_messy_batch.py`, 9 students, 19 pages, 36 parts): stacked PDFs and loose photos split per student, HEIC/EXIF/sideways pages, continuation text, junk files skipped → `summary/vlm_comparison/messy.csv` (D9 second addendum)
- [x] Incomplete students (unread page after 3 tries): flagged, red in Excel, no feedback PDF, "Retry unread pages" in Review
- [x] Feedback PDF per student (`marking/feedback.py`, zip download); instructor changes show only the instructor's reason
- [x] App polish: plain-English flag names, problems-first student list, readable batch and saved-rubric names, batch removal to `data/marking/trash`, question papers auto-excluded, Streamlit usage stats off (`.streamlit/config.toml`)
- [x] Real handwritten batch with instructor marks → accuracy on real scripts (D12, `summary/real_a1/`; 6 scripts, tuned on them)
- [x] Held-out real batch (D14, `summary/real_a2/`; 10 Assignment 2 scripts, reference marks by Claude, blind)
- [ ] Optional: clean uncached `mistral-small3.2:24b` re-run (current rows were distorted by memory swapping)
- [x] `qwen3-vl:30b-a3b-instruct` row in the comparison; moderation filter for no-change issues (D9 addendum)

## Phase 6c: Local web app (D10, 8 Dec)

- [x] FastAPI server (`src/gradeai/api/`, `scripts/serve.py`) on `127.0.0.1:8600` only: rubric library, folder scan and upload (zip-slip safe), background grading jobs saved to disk (stop, resume after a stop or restart, one at a time), review, Excel and feedback-PDF downloads; mutating requests need the app header; files served only from the work folder
- [x] React front end (`frontend/`, built into `src/gradeai/api/static/` and committed, so no Node is needed to run it): batches home, 3-step new batch (rubric: draft from paper / paste scheme / saved / type; scripts: folder, Browse, upload; check & start with model notes and a rough time), live job page, review screen (page viewer, marks with evidence and second opinion, change with reason, fix or confirm name, reviewed state, keyboard J/K/R), class overview, flags, change log, rubric library
- [x] Atomic writes for results, cache and rubrics (`utils/atomic.py`); `tests/test_api.py` (21 tests: guards, path safety, marks, identity, trash, rubrics, scan, upload, jobs)
- [x] Walked in the browser on the synthetic messy folder: started a batch from the UI (9 students), flags filter, identity fix and confirm, rubric library → new batch, remove batch; drafting from the paper (about 60 s) and pasting a scheme (about 10 s) checked through the API; stop and resume checked through the API
- [ ] Not yet checked in the browser: file upload and drafting from a paper (the test browser cannot attach files; both endpoints are covered by tests or API calls)

## Phase 7: Submission (17 – 18 Dec)

- [ ] IEEE report (≤ 12 pages)
- [x] Model card (`reports/model_card.md`: trained scorer and the marking app's reader, all numbers from results files; final-family choice still pending)
- [~] Reproducibility check from a clean clone: fresh clone of `web-app` passes `pytest` (100 passed, 1 skipped: raw SAF data must be downloaded with `scripts/prepare_data.py --download`). Per-run records (config, meta, metrics) of the 16 fine-tuned runs are now committed; the frozen-family run folders are not on this laptop. Not yet done: a fresh environment from `requirements.txt` and re-running one training config.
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
| 2026-12-04 | GPU fine-tuning (Claude Code) | New local branch `gpu-finetune` off `branch1` (uncommitted). Added Apple-GPU device selection (`utils/device.py`), split backbone/head learning rates (`training/optim.py`), INT8 engine fix for Apple silicon (`optimize/quantize.py`, fixed a test that failed on Mac), fine-tuned config family (D7) and `scripts/run_finetune_experiments.py`. Re-downloaded data (same 4,279 / 975 rows). Smoke test on MPS: ~100 s/epoch text, ~130 s/epoch text+image. Full run launched; log in `experiments/results/logs/finetune_run.log`. Shifted set to be evaluated once more at the end (D8, disclose). Runs' `git_commit` points at 885a332 but the code includes these uncommitted changes. |
| 2026-12-04 | Fine-tune results (Claude Code) | Full fine-tuned run finished on MPS (06:35–14:18, exit 0, no crashes): 15 runs, INT8, distillation, calibration, robustness, one shifted evaluation (second look, D8). Numbers in Phases 4–5 above. Fine-tuning did not improve in-distribution QWK over the frozen family; it improved rejection coverage. `app/state.py` now loads the final model and its own T/threshold from `summary/finetune/trust_summary.json` (falls back to the frozen summary only if that model's weights exist locally); checked by grading one sample answer through `GradingEngine.from_run_dir`. Still uncommitted on `gpu-finetune`. |
| 2026-12-04 | Split-gap analysis (Claude Code) | Added `scripts/analyze_split_gap.py` and `reports/split_gap_analysis.md`: decomposed pooled QWK into between-question and within-question parts on val/test only. Rejected the paraphrase-memorisation hypothesis. Disclosed one direct read of shifted-set label/source counts that bypassed the logged loader. No model re-run, nothing committed. |
| 2026-12-07 | App check (Claude Code) | Walked all 5 app pages in a browser with the synthetic demo: setup, rubric approval, batch grading with the fine-tuned model (T=3.06, threshold 0.60; 6 criterion marks, 4 flagged), review override with audit log, analytics, Excel marksheet and feedback PDFs all work. Fixed: (1) overrides now append an 'Instructor review … Reason' line to the feedback so student PDFs show the final decision; (2) the Docker code sandbox uses `--pull never` and reports a missing image clearly instead of a false student timeout. Setup step: run `docker pull python:3.11-slim` once. Observed for the report: the model proposes ~2.7/4 even for wrong answers; the low-confidence review flag catches them. |
| 2026-12-07 | Code sandbox check (Claude Code) | Pulled `python:3.11-slim` (215 MB unpacked). Ran real student code in the sandbox: correct/wrong code scored per test, infinite loop stopped at 5 s, network call failed with `URLError`, writes to the read-only mount refused. Fixed a leak: a timed-out container kept running after the CLI was killed; containers are now named and `docker kill`ed on timeout (test added). |
| 2026-12-08 | Handwritten marking app, D9 (Claude Code) | Rebuilt the app around a local vision-language model via Ollama (student work never leaves the computer): `src/gradeai/marking/`, `webapp/app.py`, `scripts/{mark_folder,make_sample_batch,compare_vlms}.py`, 8 tests (`pytest` 43 passed). Synthetic batch, 16 parts (`summary/vlm_comparison/samples.csv`): `qwen3-vl:8b-instruct` 93.8% exact, MAE 0.062 marks, 50.5 s/page, 4/4 students identified; `mistral-small3.2:24b` 75.0% exact, MAE 0.219, 100.2 s/page; trained-scorer second opinion MAE 0.767–0.783. Qwen3-VL default tags are thinking models that ignore `think:false` and stalled for about an hour, so the app defaults to the `-instruct` tags. Checked the instructor mark change in the browser: JSON, overrides log and Excel all update. Synthetic only; not yet tested on real handwriting. Uncommitted. |
| 2026-12-08 | VLM comparison + moderation fix (Claude Code) | Added `qwen3-vl:30b-a3b-instruct` (19 GB) to the synthetic comparison: 87.5% exact, MAE 0.125, 43.0 s/page. Its consistency check flagged 10 of 16 parts while calling most marks fair; moderation issues now need a suggested mark that really differs (`consistency.keep_issue`, test added). `compare_vlms.py` now reports how many wrong marks got a flag and keeps uncached timings (`cached`, `timing_run_dir`; cache hits are recorded in run metadata). On this batch every wrong mark had at least one flag: 8b 1/1 (4 of 15 correct parts also flagged), 30b 2/2 (2 of 14), mistral 4/4 (3 of 12). Review tab: the reason box now clears after a save. `pytest` 44 passed. Synthetic only. Uncommitted. |
| 2026-12-08 | Messy folders + app polish (Claude Code) | Work across 54487c5 and this commit: synthetic messy batch (9 students, 19 pages; `summary/vlm_comparison/messy.csv`: 8b-instruct 91.7% exact, MAE 0.069, 44.3 s/page; 30b-a3b-instruct 94.4%, MAE 0.056, 35.5 s/page; both found 9/9 students; Mistral rows distorted by memory swapping). Added splitting of multi-student files, continuation text, incomplete-student handling with retry, feedback PDFs, unloading other models before grading, batch removal to trash, readable batch/rubric names, plain-English flags. Walked the whole app in the browser on the messy folder: question paper auto-excluded, 9 students graded, Excel + 9 feedback PDFs written, incomplete-student banner and batch removal checked. Corrected D9 addendum timings to match the CSVs (earlier log rows quote older runs). `pytest` 50 passed. Synthetic only. |
| 2026-12-08 | Local web app, D10 (Claude Code) | Replaced the Streamlit screens with a local FastAPI server and a React front end (Phase 6c); Streamlit kept as a fallback. Fixed while testing: batch removal wrote to the fixed `data/marking/trash` instead of the app's work folder; identity flags now clear when the instructor saves or confirms the name; review order no longer jumps after an edit; Enter saves a name fix. `pytest` 71 passed. Synthetic only. |
| 2026-12-08 | Rename to Classify, D11 (Claude Code) | Every visible name (web app, Streamlit screens, README, CLAUDE.md, requirements spec, model card, schema and report titles, `X-Classify` header) now says Classify; the Python package stays `gradeai`. Removed the duplicate 18:57 synthetic batch to `data/marking/trash`. `pytest` 71 passed. |
| 2026-12-09 | Real scripts, D12 (Claude Code) | First real batch: 6 AI341 Assignment 1 scripts (59 pages, owner's permission, kept in git-ignored `data/`). Made page reading survive repetition loops (strict schema, streamed loop cut + salvage, 500 = failed attempt) and fixed label/identity rules found on it. Against the instructor's content marks (/79): local grader as run part MAE 0.977, 44.7% exact, totals 19.25 low on average; same readings with fixed label code MAE 0.713, 52.7% exact, 12.67 low; Claude by hand (not blind) MAE 0.050, 91.3% exact. 36 of 52 marks off by >= 1 had a flag. Numbers in `experiments/results/summary/real_a1/`. `pytest` 76 passed. Uncommitted. |
| 2026-12-09 | Whole-problem fallback, D12 item 6 (Claude Code) | A part with no answer is marked against its whole problem's text and flagged. Same cached readings: part MAE 0.713 -> 0.577, exact 52.7% -> 56.7%, totals 12.67 -> 7.75 low on average. Tuned on the same 6 scripts, so optimistic; need held-out real scripts. `pytest` passes. Uncommitted. |
| 2026-12-09 | D12 second half + OCR comparison (Claude Code) | Cut pages re-read in halves; repeated-line guard; tolerant marking prompt; risk levels and page links in the review screen. Same 6 scripts: part MAE 0.577 -> 0.420, mean abs. error on a student's total 2.50. Re-mark from corrections made held-out marks worse (16 parts worse, 7 better), so its button is hidden. Seven local OCR readers compared: none separates look-alike symbols reliably (best deepseek-ocr 8/18, current 5/18); reader kept. Next: held-out real scripts. `pytest` 83 passed, 11 warnings. |
| 2026-12-10 | D13 (Claude Code) | Fresh end-to-end runs on the 6 real scripts. The D12 reading-prompt additions made marks worse (part MAE 0.420 -> 0.517; the reader copied question text into 6 answers), so they were removed: app now part MAE 0.443, totals 2.75 marks low. DeepSeek-OCR text as a reader hint was much worse (MAE 0.703, totals 11.08 low; reader copied its errors), rejected. Added: question-echo flag, roll numbers matched by digits (a 'Key # 2023999' page split a script), rubric drafting one entry per sub-part (23 of 25 parts on the real paper; marks still need the instructor), anonymised scoring tool `scripts/evaluate_marking.py` for the held-out test, optional parallel part marking (only 9% faster here, off), experiment runs moved out of the batch list. `pytest` 91 passed. Uncommitted. |
| 2026-12-11 | D14 held-out test (Claude Code) | 10 real Assignment 2 scripts (137 pages, git-ignored). Claude wrote the rubric from the paper (no key) and marked all 10 by hand, blind. Held-out run (only dotted part numbers added beforehand): part MAE 0.429, 72.1% exact, totals 8.18 marks low; 38 of 43 wrong parts rated high/medium risk. Fixes tuned on the same scripts: label assembly, question-echo drop, sideways pages turned upright, gap and tail half-page re-reads, retry for criteria the marker skipped, re-read flags no longer thrown away (bug). Tuned: part MAE 0.222, totals 1.12 low (optimistic). Rejected: zeroing marks for unlabelled sub-parts (+23 abs error), bottom-half tail re-reads (duplicates, one misfiled). Rubric draft from the 10-page paper: 22 -> 28 of 28 items (headings, instructions, optional part dropped; each item missing from the numbering asked for on its own), still needs the instructor's marks (158 vs 100). A1 answers unchanged. `pytest` 101 passed. Uncommitted. |
| 2026-12-11 | Re-evaluation fixes (Claude Code) | README rewritten to match D9-D14 (who proposes marks, real-script results, Ollama setup, layout); CLAUDE.md model tag fixed (`-instruct`); model card filled from results files; failure cases 7-13 added for the marking app on real scripts; `evaluate_marking.py` now reports the trained scorer's second opinion (held-out A2: scorer MAE 1.09 vs app 0.33 on the same parts, flag caught 20 of 33 wrong marks with 55 false alarms) and writes LF line endings; per-run record files committed; clean-clone `pytest` passes. `pytest` 102 passed. |
| 2026-12-11 | D15 batch resilience (Claude Code) | One bad script no longer stops a batch (flagged placeholder, Retry unread pages redoes it, re-opening the file); resume skips students already finished (`partial_results.json` is now read back); 3 failures in a row stop the batch with progress saved; Stop can no longer be swallowed. Fixed a D14 bug: `retry_incomplete` used `reread_flags` without importing it. `tests/test_batch_resume.py` (5 tests). Browser check of the whole app on real A1 files passed (draft, approve, upload, mark, Stop/Resume skipping the finished student, review change, Excel and feedback export); it found rubric drafts ignoring printed problem totals and losing parts at a page break, now checked against the paper's text layer. |
| 2026-12-17 | D16 speed (Claude Code) | Timed every model call (counts only) on 3 real A2 scripts (39 pages); one setting per arm, keep rule part MAE <= 0.18 and exact >= 0.80. Baseline 90.6 min (139 s/page), part MAE 0.152. Kept: 3 students at once, 67.7 min (104 s/page), identical marks; now the default in `scripts/serve.py` (private Ollama with 3 slots on port 11436). Rejected on accuracy: one call per problem (0.193), short reasons (0.223, marking 48% faster), 1280 px pages (0.396), shorter question list (0.229, slower), 4B reader (0.366, not faster). The 4B arm found an export crash on control characters: fixed, and results.json is now saved before the workbook. Mac replay of 40 calls matched the real run (86.3 vs 86.4 min), so the GPU notebook can give a fair ratio; GPU not yet run. Opt-in fast mode (parallel + one-sentence reasons, `GRADEAI_SHORT_REASONS=1`): 53.8 min (83 s/page), part MAE 0.229. `pytest` 115 passed. Uncommitted. |
