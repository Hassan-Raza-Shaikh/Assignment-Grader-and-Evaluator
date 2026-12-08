# Classify

_Formerly GradeAI (D11). The Python package is still imported as `gradeai`._

An explainable, rubric-aware multimodal deep learning system for assisted academic grading.
AI341 Deep Neural Networks semester project, GIKI, Fall 2026. Track C (Multimodal). Deadline **18 December 2026**.

> **Status:** scaffold only. No data, models, or results exist yet. See [docs/STATUS.md](docs/STATUS.md).

## What it does

An instructor uploads an assignment PDF and a batch of student submission PDFs (typed or handwritten).
Classify extracts the questions, proposes a rubric for the instructor to approve, splits each submission
into per-question answers, and scores each answer criterion by criterion. Every mark comes with evidence
from the submission, a calibrated confidence, and a "needs human review" flag when the model is unsure.
The instructor reviews, overrides where needed, and exports a marksheet and per-student feedback PDFs.

The project has two parts, and the first one matters more for the course:

1. **Research:** a small trained scoring model (≤ 25M params target) with a baseline, ablations,
   efficiency study, robustness tests, calibration, rejection, explainability, and failure analysis.
2. **Software:** a working prototype that wraps the model in an end-to-end grading workflow.

The LLM is **not** the scorer. It drafts rubrics and turns recorded decisions into readable feedback.
Marks come from the trained model plus deterministic checks (SymPy for maths, sandboxed tests for code).

## Repository layout

```text
.
├── CLAUDE.md                 Handoff instructions for AI coding assistants (read first)
├── docs/
│   ├── project_spec.md       Full project specification (source of truth)
│   ├── STATUS.md             Progress tracker and roadmap: update every session
│   ├── DECISIONS.md          Design decisions log, with reasons
│   ├── requirements_spec.md  Deliverable 1: ranked, conflicting targets
│   ├── ai_usage_disclosure.md
│   └── data/                 Dataset schema, annotation guide, data inventory
├── configs/                  YAML configs: one file per experiment run
├── schemas/                  Rubric JSON schema, annotation CSV template
├── src/gradeai/              The Python package (all real code lives here)
│   ├── utils/                Seeding, config loading, paths
│   ├── data/                 Dataset loading, leakage-safe splits, shifted-set lock
│   ├── models/               Text encoder, visual encoder, fusion, scoring head
│   ├── training/             Training loop and losses
│   ├── evaluation/           Metrics, calibration, rejection, robustness, latency
│   ├── explain/              Token attribution, Grad-CAM
│   ├── optimize/             Quantization, distillation
│   ├── documents/            PDF extraction, OCR, question/answer segmentation
│   ├── grading/              Hybrid engine, math verifier, code sandbox, LLM helpers, review policy
│   ├── reporting/            Excel marksheet, feedback PDFs, class analytics
│   └── db/                   SQLite/SQLAlchemy models
├── app/                      Streamlit prototype
├── scripts/                  CLI entry points (prepare data, train, evaluate)
├── notebooks/                Colab/Kaggle notebooks for GPU training and analysis
├── experiments/results/      Per-run metrics (JSON/CSV) and figures
├── reports/                  Model card, failure cases, IEEE report, contribution statement
├── data/                     Local data (git-ignored: never commit student data)
├── sample_data/              Small synthetic demo files, clearly labelled synthetic
└── tests/                    Pytest unit tests
```

## Setup

```bash
conda create -n gradeai python=3.11 -y
conda activate gradeai
pip install -r requirements.txt
pip install -e .
pytest
```

OCR dependencies are heavy and optional: `pip install -r requirements-ocr.txt`.
The code-execution sandbox needs Docker.

Once the environment works, freeze it for reproducibility:

```bash
pip freeze > requirements.lock.txt
```

## Running things

| Task | Command |
|---|---|
| Train one config | `python scripts/train.py --config configs/experiments/baseline_minilm.yaml --seed 0` |
| Evaluate on in-distribution test | `python scripts/evaluate.py --run experiments/results/<run_id>` |
| Shifted test (once, at the end) | `GRADEAI_ALLOW_SHIFTED=1 python scripts/evaluate.py --run <run_id> --split shifted` |
| Marking app (local web app, needs Ollama) | `python scripts/serve.py` → opens http://127.0.0.1:8600 |
| Rebuild the app's front end after editing `frontend/` | `cd frontend && npm install && npm run build` |
| Older Streamlit marking screens (fallback) | `streamlit run webapp/app.py` |
| Typed-PDF prototype (research model only) | `streamlit run app/streamlit_app.py` |

These scripts are stubs until the baseline is implemented.

## Course rules that shape the code

- The shifted test set is never used for training, tuning, or model selection, and is reported once.
  The loader refuses to open it unless `GRADEAI_ALLOW_SHIFTED=1` is set, and logs every access.
- Every reported number comes from a saved config + seed + results file. Ablations use ≥ 3 seeds (mean ± std).
- No fabricated data, labels, or results. Synthetic examples are labelled synthetic.
- Training must fit free Colab/Kaggle GPUs.
- AI assistant use is disclosed in [docs/ai_usage_disclosure.md](docs/ai_usage_disclosure.md).
