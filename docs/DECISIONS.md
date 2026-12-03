# Design decisions

One entry per decision. Status is **Proposed** until the team agrees or data confirms it, then
**Accepted**. If you reverse a decision, mark it **Superseded** and add a new entry; do not delete history.

Template:

```text
## Dn: Title
Status · Date
Decision:
Why (which AI341 requirement / spec section):
Trade-off:
Revisit if:
```

---

## D1: Single Python package instead of separate `backend/` and `deep_learning/`
Accepted · 2026-12-01

**Decision:** All code lives in `src/gradeai/`, with subpackages for documents, models, grading, etc.
The app and scripts import from it. This replaces the spec §18 split into `backend/` and `deep_learning/`.

**Why:** The app must call the exact trained model and preprocessing used in experiments. One package
means one implementation of preprocessing, no `sys.path` hacks, and one test suite. Serves the
reproducibility requirement and keeps the code easy to defend in the viva.

**Trade-off:** Less separation between "web" and "ML" code. Acceptable at this size.

## D2: Streamlit + SQLite for the prototype (not React + Flask + PostgreSQL)
Accepted · 2026-12-01

**Decision:** Build the prototype in Streamlit, store state in SQLite via SQLAlchemy.

**Why:** The spec allows Streamlit "for a faster prototype" (§16). With 17 days left, a React frontend,
Flask API, and Postgres server would take time away from the research work, which carries 75 of 100
marks. SQLAlchemy keeps a later switch to PostgreSQL to a connection-string change.

**Trade-off:** Less polished UI, single-user. The brief only needs a working prototype that returns
predictions, confidence, and advice.

**Revisit if:** the research deliverables are done early and a team member wants to build a React UI.

## D3: Ordinal classification of normalised score levels
Accepted · 2026-12-01

**Decision:** Predict, for each answer × criterion, a probability distribution over K ordered score
levels of the criterion maximum. Confirmed K = 5 levels {0, 0.25, 0.5, 0.75, 1.0} × max marks
via `gradeai.data.schema.marks_to_level`.
Report MAE/RMSE on the marks implied by the expected or arg-max level as well.

**Why:** The brief's reference targets (macro-F1, macro recall on high-cost classes, ECE) are
classification metrics (spec §5.1 warns not to compare metrics that do not fit the formulation).
An ordinal formulation gives class probabilities for calibration and rejection, and QWK for agreement,
while still supporting mark-level MAE. Confirmed cleanly against both SAF and Mohler2011 datasets.

**Trade-off:** Discretisation loses fine-grained marks (e.g. 1.5/5 when levels are quarters).

**Revisit if:** a later dataset has continuous scores that require finer than 5-level bins.

## D4: Public short-answer datasets as the primary training source
Accepted · 2026-12-01

**Decision:** Train and validate on two CC-BY-4.0 university CS short-answer datasets:
SAF Communication Networks (English) and Mohler et al. (2011) Data Structures (`raw_oe.parquet`).
Hold out SAF `test_unseen_questions` + Mohler unseen exams `E11`–`E12` (excluding 2 repeated
question texts) as the locked shifted test set. Any GIKI data obtained later will be added as extra
shifted/OOD evaluation data.

**Why:** Collecting and double-annotating 200–500 local examples in under a week is the project's
biggest risk (spec §11, §21). SAF + Mohler provide 4,279 in-distribution + 975 unseen-question
shifted university CS answers immediately, plus double-rater marks in Mohler and human feedback in SAF.

**Trade-off:** Public data is typed text with question-level holistic (`C1`) scores, so
the multimodal and criterion parts need a smaller, separately described subset in Phase 3.

**Revisit if:** a large GIKI dataset becomes available early.

## D5: Primary latency unit (from spec §2)
Accepted · 2026-12-01

**Decision:** "One sample" for the ≤ 100 ms target = one preprocessed answer × criterion forward pass,
batch size 1, on CPU and on the Colab GPU. PDF rendering, OCR, and LLM calls are timed and reported
separately.

## D6: Siamese frozen pretrained encoders + trainable fusion/head on CPU
Accepted · 2026-12-03

**Decision:** Encode `(question + criterion + reference)` and `student_answer` separately with frozen
pretrained transformers (`encoding_mode: siamese`, `freeze_backbone: true`), form explicit comparison
features `[h_ref, h_ans, |h_ref - h_ans|, h_ref * h_ans, cos(h_ref, h_ans)]`, and train the fusion
layer + `OrdinalHead` (`lr: 1.0e-3`, `epochs: 25`, `patience: 6`) using cached backbone features.

**Why (AI341 compute & reproducibility requirements):** Full 6-layer MiniLM fine-tuning on a 4-thread
CPU took 9.3 hours for a single run (`baseline_minilm seed=0`, `val_qwk=0.0571`) and would require ~4–5
days for 15 ablation runs. Freezing the pretrained encoders reduces all 16 runs to ~15–20 minutes on CPU,
and separating reference vs. answer embeddings raised validation QWK from `0.0571` to `0.2723` in
controlled validation probing.

**Trade-off:** Backbone weights are not domain-adapted. End-to-end fine-tuning remains available by
setting `freeze_backbone: false` on a GPU.
