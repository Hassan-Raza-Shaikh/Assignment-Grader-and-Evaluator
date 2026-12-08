# CLAUDE.md: handoff for AI coding assistants

You are picking up **Classify**, an AI341 (Deep Neural Networks) semester project at GIKI, due
**18 December 2026**. Read this file, then [docs/STATUS.md](docs/STATUS.md), before doing anything.
The full specification is [docs/project_spec.md](docs/project_spec.md); treat it as the requirements.
The project was called **GradeAI** until D11; the spec, older logs and the Python package (`gradeai`) keep that name.

## Start of every session

1. Read [docs/STATUS.md](docs/STATUS.md) to see what is done, in progress, and next.
2. Read [docs/DECISIONS.md](docs/DECISIONS.md) so you do not reopen settled choices without reason.
3. Inspect the code you are about to touch. Do not assume a stub has been implemented.
4. Pick the next unchecked item on the critical path (STATUS.md) unless the user says otherwise.

## End of every session

1. Tick off finished items in STATUS.md and add a dated line to its session log.
2. Record any design decision in DECISIONS.md (what, why, which course requirement it serves, trade-off).
3. If you used an AI assistant to write code, add a line to [docs/ai_usage_disclosure.md](docs/ai_usage_disclosure.md).
4. Make sure `pytest` passes.

## Non-negotiable rules

These come from the course brief and the spec. Breaking any of them can cost marks or fail the viva.

1. **Never invent results.** No made-up datasets, labels, metrics, citations, licenses, or "completed"
   experiments. A number appears in a report only if a results file in `experiments/results/` produced it.
2. **The research model is the point.** The trained scorer in `src/gradeai/models/` is the research
   contribution (ablations, calibration, efficiency, robustness). Since D9 the app's marks are proposed
   by a *local* vision-language model and the trained scorer re-scores every answer as an independent
   second opinion that flags disagreements. Keep it in the loop, report the comparison, and never send
   student work to a cloud LLM.
3. **Shifted test set is locked.** Never train, tune, early-stop, threshold, calibrate, or select models
   on it. Access goes through `gradeai.data.shifted.load_shifted_test()`, which needs
   `GRADEAI_ALLOW_SHIFTED=1` and logs every access. Report it once at the end.
4. **Leakage-safe splits.** Split by question/assignment (and student where possible), never by
   individual answer. Use `gradeai.data.splits.group_split`. Calibration and rejection thresholds are fit
   on validation only.
5. **Reproducibility.** Every run = one YAML config in `configs/` + a seed. Runs write their config,
   seed, git commit, and metrics to `experiments/results/<run_id>/`. Ablations: one factor at a time,
   ≥ 3 seeds, report mean ± std.
6. **Privacy.** Real student PDFs and marks live only in `data/` (git-ignored). Never commit them. Never
   send student data to an external API unless the user has confirmed permission for that data.
7. **Untrusted code.** Student code runs only inside the Docker sandbox in
   `gradeai.grading.code_runner` (no network, memory/CPU/time limits). Never `exec` it on the host.
8. **Explanations must be grounded.** Feedback text is built from the criterion, the model output,
   verifier results, and cited evidence spans. Never write a reason that is not in the record.
9. **Keep it explainable.** Team members must defend every line in an individual viva. Prefer plain,
   readable PyTorch over clever abstractions. Add short docstrings that say *why*.
10. **Narrow scope honestly.** If time runs out, cut features and state the limitation. Never overclaim
    (e.g. "understands arbitrary diagrams/handwriting").
11. **Before a major architectural change,** state which course requirement it serves and the trade-off,
    and log it in DECISIONS.md.

## Architecture in one picture

```text
App (D9 engine in src/gradeai/marking/; D10 UI: src/gradeai/api/ + frontend/), all local via Ollama:
question paper (+ answer key) ─► rubric.draft_rubric (VLM) ─► instructor edits + approves rubric
folder of PDFs/photos (any nesting) ─► ingest (group per student, render pages)
   ─► grader.transcribe_page (VLM reads handwriting per page) ─► answers per question part
   ─► grader.grade_answer (VLM, per part × criterion: marks + reason + quoted evidence)
   ─► second_opinion (trained scorer from models/) ─► flags on big disagreement
   ─► consistency (near-duplicates + cross-student VLM moderation) ─► flags
   ─► instructor review/overrides in webapp ─► export (Excel: Marks, Deductions, Answers, Flags, Rubric)

Research (unchanged): data/ ─► models/ (TextEncoder → optional VisualEncoder → Fusion → ScoringHead)
   ─► training/ ─► evaluation/ (calibration, rejection, robustness, shifted) ─► optimize/ (INT8, distill)
The old typed-PDF prototype (app/, grading/engine.py, documents/) is kept but no longer the main app.
```

Model (spec §9): `TextEncoder(question, criterion, answer)` → optional `VisualEncoder(crop)` → `Fusion`
→ `ScoringHead` → calibrated score distribution per criterion.

## Where things go

| Kind of work | Location |
|---|---|
| Reusable code | `src/gradeai/<subpackage>/` |
| Command-line entry points | `scripts/` (thin: parse args, call package code) |
| Experiment settings | `configs/experiments/*.yaml` (inherit from `configs/base.yaml`) |
| Run outputs | `experiments/results/<run_id>/` (metrics.json, config.yaml, predictions.csv) |
| Aggregated tables/figures for the report | `experiments/results/summary/` |
| GPU training on Colab/Kaggle | `notebooks/` (notebooks call package code; no logic lives only in a notebook) |
| Prose deliverables | `reports/` and `docs/` |
| Raw/processed data | `data/` (git-ignored) |

## Commands

```bash
pip install -r requirements.txt && pip install -e .   # setup
pytest                                                # tests
python scripts/train.py --config configs/experiments/baseline_minilm.yaml --seed 0
python scripts/serve.py                               # marking app at http://127.0.0.1:8600 (needs Ollama + a vision model)
cd frontend && npm install && npm run build           # only after editing the React front end (D10)
streamlit run webapp/app.py                           # older Streamlit marking screens (fallback)
ollama pull qwen3-vl:8b                               # local vision model (others: mistral-small3.2:24b, qwen3-vl:30b)
docker pull python:3.11-slim                          # code-question sandbox image
```

## Course deliverables and marks (spec §20)

| Marks | Deliverable | Where it lives |
|---|---|---|
| 10 | Problem, requirements, ranked conflicting targets | `docs/requirements_spec.md` |
| 15 | Data analysis + baseline (in-dist vs shifted) | `docs/data/`, `experiments/results/baseline*` |
| 20 | Model design + ≥ 4 ablations × ≥ 3 seeds | `configs/experiments/ablation_*`, results summary |
| 10 | ≥ 2 efficiency strategies + Pareto plot | `src/gradeai/optimize/`, results summary |
| 20 | Robustness, calibration, rejection, OOD, ≥ 5 failure cases | `src/gradeai/evaluation/`, `reports/failure_cases.md` |
| 10 | Prototype + model card | `src/gradeai/api/` + `frontend/` (marking app), `app/` (typed-PDF prototype), `reports/model_card.md` |
| 15 | IEEE report (≤ 12 pages) + viva | `reports/technical_report/` |

Marks reward reasoning and evidence, not hitting targets. An honest miss with analysis beats a fake hit.
