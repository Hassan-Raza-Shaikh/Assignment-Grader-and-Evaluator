# Classify

_Formerly GradeAI (D11). The Python package is still imported as `gradeai`._

An explainable, rubric-aware multimodal deep learning system for assisted academic grading.
AI341 Deep Neural Networks semester project, GIKI, Fall 2026. Track C (Multimodal). Deadline **18 December 2026**.

> **Status:** experiments, the marking app and the real-script tests are done; the report, model card and viva prep
> remain. See [docs/STATUS.md](docs/STATUS.md).

## What it does

An instructor gives the question paper (and an answer key if there is one) and a folder of student scripts:
PDFs or phone photos, typed or handwritten, in any folder layout. Classify drafts a rubric for the instructor
to edit and approve, groups the pages by student, reads each page's handwriting, and marks every part
criterion by criterion, with a reason and a quoted piece of the student's work as evidence. Marks it is
unsure of are flagged with a risk level. The instructor reviews, changes marks with a reason, and exports an
Excel marksheet and per-student feedback PDFs. Everything runs on the instructor's own computer.

The project has two parts, and the first one matters more for the course:

1. **Research:** a small trained scoring model (≤ 25M params target) with a baseline, ablations,
   efficiency study, robustness tests, calibration, rejection, explainability, and failure analysis.
2. **Software:** a working prototype that wraps the model in an end-to-end grading workflow.

Since D9 the marks are proposed by a **local** vision-language model (`qwen3-vl:8b-instruct` via Ollama), because
the trained scorer cannot read handwriting and is not accurate enough to mark alone. The trained scorer
re-scores every answer as an independent second opinion and flags large disagreements. Student work is never
sent to a cloud service. Accuracy on real scripts (against the instructor's or a blind reference marker's marks):

| Real scripts | Part MAE (marks) | Students' totals | Results |
|---|---|---|---|
| 6 Assignment 1 scripts (instructor marks; fixes tuned on them) | 0.443 | 2.75 low on average | `experiments/results/summary/real_a1/` |
| 10 Assignment 2 scripts, held-out run | 0.429 | 8.18 low | `experiments/results/summary/real_a2/` |
| Same 10 scripts after fixes tuned on them (optimistic) | 0.222 | 1.12 low | same folder |

On the held-out Assignment 2 run the trained scorer's own error was 1.09 marks a part against the app's 0.33 on
the same parts; its disagreement flag caught 20 of the 33 wrong marks. Decisions and caveats: `docs/DECISIONS.md`
(D9-D14).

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
│   ├── db/                   SQLite/SQLAlchemy models
│   ├── marking/              The marking app's engine (D9-D14): intake, page reading, marking, flags, export
│   └── api/                  Local FastAPI server for the marking app (D10); built front end in api/static/
├── frontend/                 React + TypeScript source of the marking app's screens
├── webapp/                   Older Streamlit marking screens (fallback)
├── app/                      Typed-PDF prototype (research model only, pre-D9)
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

The marking app needs [Ollama](https://ollama.com) and a vision model on the same computer. Use the `-instruct`
tag: the default Qwen3-VL tags are thinking models that stalled for about an hour in our tests (D9).

```bash
ollama pull qwen3-vl:8b-instruct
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
| Marking app (local web app, needs Ollama; marks 3 students at once, `--workers 1` for one at a time) | `python scripts/serve.py` → opens http://127.0.0.1:8600 |
| Marking app, opt-in fast mode (shorter reasons, slightly less accurate, D16) | `GRADEAI_SHORT_REASONS=1 python scripts/serve.py` |
| Time the marking pipeline (D16) | `python scripts/speed_bench.py --folder <scripts> --rubric <rubric.json> --reference <marks.csv> --arms baseline parallel3` |
| Rebuild the app's front end after editing `frontend/` | `cd frontend && npm install && npm run build` |
| Older Streamlit marking screens (fallback) | `streamlit run webapp/app.py` |
| Typed-PDF prototype (research model only) | `streamlit run app/streamlit_app.py` |
| Score a marking run against instructor marks (anonymised) | `python scripts/evaluate_marking.py --run data/marking/runs/<run> --marks <csv> --out experiments/results/summary/<name>` |

## Course rules that shape the code

- The shifted test set is never used for training, tuning, or model selection. The loader refuses to open
  it unless `GRADEAI_ALLOW_SHIFTED=1` is set, and logs every access. It was evaluated twice (frozen family,
  then the fine-tuned family with the owner's approval, D8); the report must disclose this.
- Every reported number comes from a saved config + seed + results file. Ablations use ≥ 3 seeds (mean ± std).
- No fabricated data, labels, or results. Synthetic examples are labelled synthetic.
- Training must fit free Colab/Kaggle GPUs.
- AI assistant use is disclosed in [docs/ai_usage_disclosure.md](docs/ai_usage_disclosure.md).
