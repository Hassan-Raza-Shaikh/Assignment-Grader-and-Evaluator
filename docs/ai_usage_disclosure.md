# AI coding-assistant usage disclosure

The AI341 brief allows AI coding assistants for boilerplate if their use is disclosed and every team
member can explain and defend the work. Add a line whenever an assistant writes or substantially
changes code or documents.

| Date | Tool | What it produced | Reviewed/understood by |
|---|---|---|---|
| 2026-12-01 | Claude Code | Repository scaffold, handoff docs (CLAUDE.md, STATUS, DECISIONS), stub modules, metrics/split/seed utilities and their tests | _fill in_ |
| 2026-12-01 | Antigravity | Part-by-part plan PDF (`docs/GradeAI_Part_by_Part_Plan.pdf`), NumPy fallback in `src/gradeai/evaluation/metrics.py`, `requirements.lock.txt` | _fill in_ |
| 2026-12-01 | Antigravity | SAF & Mohler dataset loaders (`src/gradeai/data/sources/`), `scripts/prepare_data.py`, `notebooks/01_data_analysis.ipynb`, `tests/test_data_schema.py`, data inventory/decisions updates | _fill in_ |
| 2026-12-01 | Antigravity | Phase 2 baseline model/training/latency code (`dataset.py`, `text_encoder.py`, `scoring_head.py`, `grader.py`, `losses.py`, `latency.py`, `train.py`, `scripts/{train,evaluate}.py`, `notebooks/02_baseline_training.ipynb`, `tests/test_baseline_model.py`) | _fill in_ |
| 2026-12-01 | Antigravity | Phase 3 multimodal encoder/fusion (`visual_encoder.py`, `fusion.py`, updated `grader.py`/`dataset.py`/`train.py`), `prepare_multimodal_subset.py`, `math_verifier.py`, `code_runner.py`, `tests/test_multimodal_and_verifiers.py` | _fill in_ |
| 2026-12-01 | Antigravity | Phase 4 optimization & ablation pipeline (`quantize.py`, `distill.py`, `pareto.py`, `distill_tinybert.yaml`, `run_ablations.py`, `03_ablations_and_efficiency.ipynb`, `tests/test_optimize_and_ablations.py`) | _fill in_ |
| 2026-12-01 | Antigravity | Phase 5 trust, calibration, rejection, robustness & explainability (`calibration.py`, `review_policy.py`, `robustness.py`, `token_attribution.py`, `gradcam.py`, `04_trust_and_shifted_eval.ipynb`, `tests/test_trust_and_explain.py`) | _fill in_ |
| 2026-12-01 | Antigravity | Phase 6 document pipeline, hybrid grading engine, SQLite ORM, Excel/PDF reporting, 5-page Streamlit app, synthetic demo PDFs & integration tests | _fill in_ |
| 2026-12-03 | Antigravity | D6 Siamese feature-cached training/inference refactor (`dataset.py`, `text_encoder.py`, `grader.py`, `train.py`, `distill.py`, `quantize.py`, `robustness.py`, `token_attribution.py`, `gradcam.py`), Windows DLL compatibility guards (`visual_encoder.py`, `pdf_extract.py`), `scripts/run_remaining_experiments.py`, `reports/failure_cases.md` | _fill in_ |
| 2026-12-04 | Claude Code | Apple-GPU device selection, backbone/head optimizer split, INT8 engine fix, fine-tuned config family, fine-tune experiment runner, DECISIONS D7–D8 | _fill in_ |
| 2026-12-04 | Claude Code | `app/state.py` final-model selection, `scripts/analyze_split_gap.py`, `reports/split_gap_analysis.md` | _fill in_ |
| 2026-12-07 | Claude Code | Override note in feedback (`db/models.py`), sandbox image check and `--pull never` (`grading/code_runner.py`), two tests | _fill in_ |
| 2026-12-08 | Claude Code | Local VLM marking app (D9): `src/gradeai/marking/*`, `webapp/app.py`, `scripts/{mark_folder,make_sample_batch,compare_vlms}.py`, `tests/test_marking.py` | _fill in_ |
| 2026-12-08 | Claude Code | Messy-folder batch and handling (split by identity, continuation text, incomplete students and retry, model unloading), feedback PDFs (`marking/feedback.py`), app polish (`webapp/app.py`, `.streamlit/config.toml`), D9 second addendum | _fill in_ |
| 2026-12-08 | Claude Code | Local web app (D10): `src/gradeai/api/{app,jobs}.py`, `scripts/serve.py`, `src/gradeai/utils/atomic.py`, `frontend/` (React + TypeScript), review/run/ingest/rubric/llm changes in `src/gradeai/marking/`, `tests/test_api.py` | _fill in_ |
| 2026-12-08 | Claude Code | Rename GradeAI → Classify across visible names (D11) | _fill in_ |
| 2026-12-09 | Claude Code | Real-script robustness (D12): streamed loop cut and salvage, strict schema (`marking/llm.py`, `marking/schemas.py`), label and roll-number rules (`marking/grader.py`), tests; Claude also marked the 6 real scripts by hand to compare with the instructor | _fill in_ |
| 2026-12-09 | Claude Code | D12 second half: half-page re-reads, repeated-line guard, reading and tolerant marking prompts (`marking/grader.py`), risk levels (`marking/risk.py`), re-mark from corrections (`marking/review.py`, hidden), page links and risk badges in the review screen (`frontend/`), local OCR comparison (`experiments/results/summary/ocr_compare/`) | _fill in_ |
| 2026-12-10 | Claude Code | D13: fresh-run experiments and DeepSeek-OCR hint test (scratch scripts, not committed), reading-prompt revert, question-echo flag, roll-number matching, parallel part marking (`marking/grader.py`), one-entry-per-sub-part rubric drafting (`marking/rubric.py`), scoring tool (`marking/evaluate.py`, `scripts/evaluate_marking.py`, `tests/test_evaluate_marking.py`), time hints in `frontend/` | _fill in_ |
| 2026-12-11 | Claude Code | D14: held-out test on 10 real A2 scripts; Claude wrote the A2 rubric and the blind reference marks; dotted labels, assembly fixes, echo drop, gap/tail re-reads, criteria retry, re-read flags (`marking/grader.py`), sideways-page turning (`marking/ingest.py`), rubric drafting changes (`marking/rubric.py`), run/review flag handling (`marking/run.py`, `marking/review.py`), tests, `summary/real_a2/` | _fill in_ |
| 2026-12-11 | Claude Code | Re-evaluation: README and model card rewritten from results files, failure cases 7-13, trained-scorer metrics in `marking/evaluate.py` (+ test), `.gitignore` keeps per-run records | _fill in_ |
| 2026-12-11 | Claude Code | D15: resumable, failure-tolerant batches (`marking/run.py`, `review.py`, `api/jobs.py`) and `tests/test_batch_resume.py`; browser check of the marking app | _fill in_ |
