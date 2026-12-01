# GradeAI — AI341 Deep Neural Networks Semester Project
## Detailed Project Specification and Implementation Handoff

**Course:** AI341 — Deep Neural Networks  
**Institution:** Ghulam Ishaq Khan Institute of Engineering Sciences & Technology (GIKI)  
**Semester:** Fall 2026  
**Project deadline:** 18 December 2026  
**Working title:** GradeAI — An Explainable, Rubric-Aware Multimodal Deep Learning System for Automated Academic Assessment  
**Selected track:** Track C — Multimodal  
**Project ambition:** Strong semester project  
**Chosen approach:** Hybrid grading engine (custom Deep Learning model + LLM assistance + deterministic verification)  
**Submission formats:** Typed and handwritten PDFs  
**Question types:** Theory, mathematics, programming, and diagrams

> **Important status note:** This document is a project plan, not a report of completed work. All targets, architecture choices, datasets, results, and timelines below are proposals unless explicitly marked otherwise. Never invent experimental results or claim an experiment has been completed when it has not.

---

# 1. Executive Summary

GradeAI is an AI-assisted assignment evaluation platform for university instructors. An instructor uploads an assignment PDF, and the system extracts its questions, marks, instructions, equations, tables, and diagrams. If no marking rubric is provided, the system proposes an editable rubric for instructor approval.

The instructor then uploads multiple student submission PDFs. GradeAI extracts typed or handwritten content, identifies answers question by question, and evaluates each answer against the approved rubric. Its hybrid grading engine combines a trained Deep Learning model, language-model assistance for rubric and feedback generation, and deterministic verification tools for mathematics and programming where appropriate.

For every evaluation, the system should return criterion-level marks, evidence from the submission, reasons for deductions, confidence information, and a human-review recommendation when uncertain. It aggregates marks into a class marksheet and generates individual feedback reports and class-level analytics.

The project has two distinct contributions:

1. **Research contribution:** a measurable, trained, rubric-aware Deep Learning grading model, including multimodal experiments, ablations, efficiency optimization, robustness evaluation, calibration, and failure analysis.
2. **Software contribution:** an end-to-end application for assignment setup, PDF processing, batch grading, human review, reporting, and analytics.

The research contribution must remain central. A polished application that merely sends PDFs to an external LLM would not adequately demonstrate the required Deep Learning work.

# 2. Alignment with the AI341 Project Brief

The official project brief is titled **“Accuracy, Robustness and Trust Under Constraint: A Deep Learning System of Your Choice.”** It permits a team to choose a real decision-support problem and domain. It emphasizes distribution shift, unequal error costs, computational limits, uncertainty, explainability, and evidence-based trade-offs.

GradeAI fits the brief as follows:

| AI341 requirement | GradeAI interpretation |
|---|---|
| Real-world decision | Supporting instructors in assigning student marks |
| Chosen domain | Education / academic assessment |
| Track | Track C — Multimodal |
| Deep Learning model | Rubric-aware answer scoring model |
| Real-world data | Human-graded assignment answers and submission documents |
| Distribution shift | New assignments, answer styles, handwriting, scan quality, and formats |
| Conflicting targets | Grading agreement vs. latency, model size, robustness, and calibration |
| Explainability | Evidence-grounded criterion-level scoring and mark deductions |
| Uncertainty | Confidence calibration and referral to instructor review |
| Prototype | Working application that accepts inputs and returns predictions, confidence, and review/advice |
| Reporting | Technical report, model card, notebooks, and reproducible experiments |

Track C is appropriate because the system may combine text and image information: written answers, scanned handwriting, mathematical working, diagrams, graphs, and visual page regions.

The brief's suggested targets include:
- Macro recall on high-cost classes: at least 90%.
- Macro F1 on shifted test set: at least 75%.
- Model budget: at most 25M parameters.
- Inference cost: at most 100 ms per sample on a standard GPU/CPU.
- Calibration ECE: at most 0.10.

The brief says teams may adjust targets to suit their domain with written justification. These are reference targets, not guaranteed outcomes. GradeAI must define what constitutes a “sample” for latency measurement. A reasonable proposed unit is one preprocessed answer–rubric-criterion evaluation; PDF rendering and OCR latency should be reported separately.

The official brief requires:
- A requirements specification with ranked, conflicting targets and stakeholder rationale.
- A baseline trained with transfer learning or from scratch, tested in-distribution and on a shifted set.
- A justified loss, augmentation, and regularization strategy.
- At least four controlled ablations, changing one factor at a time, with mean ± standard deviation over at least three seeds.
- At least two efficiency strategies.
- Robustness tests, calibration, a rejection mechanism, explainability, and at least five failure cases with causes and fixes.
- A working prototype, technical report, model card, and individual viva.

The brief's shifted test set must never be used for training or tuning and must be reported once. Results must be reproducible using fixed seeds, saved configurations, and a requirements file. Training must fit free-tier Colab/Kaggle GPUs or the lab. AI coding assistants may be used for boilerplate with disclosure; each team member must understand and defend the work.

# 3. Problem Statement

University instructors spend substantial time manually evaluating assignments. Marking can vary across students and graders, and conventional automated approaches often struggle with semantically equivalent wording, partial credit, multi-step mathematics, handwritten submissions, diagrams, and alternative valid methods.

GradeAI will investigate whether a resource-efficient, rubric-aware Deep Learning model can evaluate student answers more consistently while remaining robust to realistic input variation and appropriately calibrated about uncertainty.

The system is intended to **assist** instructors, not autonomously make unreviewable high-stakes academic decisions. Instructors retain authority to approve rubrics, review uncertain evaluations, correct marks, and finalize results.

# 4. Objectives

1. Accept assignment PDFs and multiple student submission PDFs.
2. Extract questions, subquestions, marks, instructions, text, equations, tables, and visual regions.
3. Generate an editable proposed rubric when one is not supplied.
4. Require instructor approval of the rubric before grading.
5. Process typed and handwritten submissions, with explicit limitations for handwriting and OCR.
6. Segment submissions into question-wise answers, including answers that continue across pages or appear out of order.
7. Evaluate theory, mathematical, programming, and selected diagram questions using suitable specialized methods.
8. Award criterion-level marks and partial credit.
9. Ground explanations in actual extracted evidence and rubric criteria.
10. Estimate confidence and route uncertain cases to human review.
11. Calculate question totals and assignment totals.
12. Generate individual PDF feedback reports and a consolidated Excel marksheet.
13. Provide class-level analytics and common-mistake summaries.
14. Evaluate the model scientifically for agreement, robustness, calibration, efficiency, and failure modes.

# 5. Stakeholders and Requirements

At least three stakeholders are required.

| Stakeholder | Needs |
|---|---|
| Instructor / end user | Accurate and consistent grading, reduced workload, editable rubrics, evidence, review controls |
| Student | Fair evaluation, understandable deductions, feedback, ability to request correction through the instructor |
| University / department | Reliable records, privacy, consistency, auditability, transparent limitations |
| Operator / administrator | Manageable infrastructure, secure storage, predictable processing, error handling |

## 5.1 Proposed ranked requirements

The following are proposed measurable targets. They must be validated against the available dataset and may be revised with written rationale.

| Priority | Requirement | Proposed measure |
|---|---|---|
| 1 | Human–AI grading agreement | Establish a target using MAE and quadratic weighted kappa; proposed initial target: QWK ≥ 0.75 |
| 2 | Shift robustness | Report shifted-set performance; use the course reference macro F1 ≥ 0.75 only if the task is formulated as classification |
| 3 | High-cost error detection | Define high-cost grading errors with instructors; report recall |
| 4 | Calibration | ECE ≤ 0.10 as a proposed reference target |
| 5 | Model size | Aim for ≤ 25M parameters |
| 6 | Inference latency | Aim for ≤ 100 ms per preprocessed answer–criterion sample, measured separately from OCR/PDF processing |
| 7 | Human review | Measure uncertain-case coverage and error rate among automatically accepted cases |
| 8 | Explanation grounding | Audit whether cited evidence actually supports each mark decision |

Do not compare metrics that are not meaningful for the chosen output formulation. For example, macro F1 and macro recall require class labels; regression marks also need MAE, RMSE, and agreement metrics.

## 5.2 Conflicting targets

- More conservative rejection improves reliability but increases instructor workload.
- Larger models may improve grading quality but increase latency and memory.
- More visual input may improve diagram assessment but increase compute and preprocessing cost.
- More aggressive partial-credit rules may improve fairness but increase disagreement where rubrics are ambiguous.
- Better OCR coverage does not guarantee better grading if OCR errors distort the answer.

The report must defend the chosen operating point rather than claim every target was achieved.

# 6. Scope and Prioritization

The application should support all four selected question categories, but the semester research experiments must remain manageable.

## 6.1 Core research scope

Prioritize:
1. Theoretical/descriptive answers.
2. Mathematical answers with typed or reasonably legible working.
3. Selected diagram types where labels and structure can be assessed.

Programming answers should be supported through code extraction and deterministic test execution where practical, but do not make a general-purpose code-understanding model a separate research objective unless time and data permit.

## 6.2 Application scope

The application can expose all four categories through a common interface, with specialized evaluation backends:
- Theory: rubric-aware semantic scoring model.
- Mathematics: scoring model plus SymPy/numerical verification where possible.
- Programming: code extraction, syntax checks, sandboxed test cases, and rubric criteria.
- Diagrams: image extraction, selected visual recognition, and instructor review when uncertain.

Do not claim universal understanding of arbitrary diagrams or all handwriting. Clearly document supported cases.

# 7. End-to-End User Workflow

## 7.1 Assignment setup

1. Instructor creates an assignment.
2. Uploads the assignment PDF.
3. Optionally uploads a reference solution, marking scheme, or course notes.
4. System extracts question text, question numbers, subquestions, marks, and page regions.
5. System proposes a rubric if one is missing.
6. Instructor reviews and edits the rubric.
7. Instructor approves the rubric.
8. Assignment becomes ready for submissions.

## 7.2 Submission intake

1. Instructor uploads one or multiple PDFs.
2. Associate each file with a student identifier, preferably from a roster CSV or filename.
3. Validate PDFs and detect duplicates.
4. Store original PDFs securely.
5. Create processing jobs and display status.

For the semester version, do not attempt face recognition or complex handwritten-name recognition. Use a roster and filename/metadata mapping.

## 7.3 Document processing

1. Extract embedded text and page layout from digitally generated PDFs.
2. Render scanned pages to images.
3. Apply OCR to scanned content.
4. Attempt handwriting recognition where supported.
5. Extract mathematical expressions and image regions.
6. Preserve the original page image, extracted text, bounding boxes, and page numbers.
7. Segment answers by question and subquestion.
8. Flag uncertain segmentation or OCR for review.

Never discard original page images after extracting text. The visual evidence may be needed to assess diagrams, equations, and OCR errors.

## 7.4 Evaluation

For each answer:
1. Retrieve its question and approved rubric.
2. Identify relevant text and image evidence.
3. Run the appropriate scoring model and specialized verification tools.
4. Predict criterion-level marks.
5. Record supporting evidence and deductions.
6. Estimate confidence and apply a calibrated rejection/review rule.
7. Produce a structured evaluation record.
8. Allow instructor correction and approval.

## 7.5 Reporting

Generate:
- Question-wise marks.
- Criterion-wise marks.
- Total assignment marks.
- Individual feedback PDF.
- Consolidated Excel marksheet.
- Class average and distribution.
- Question-wise performance.
- Common misconceptions.
- Human-review queue.
- Audit trail of original AI marks and instructor changes.

# 8. Functional Modules

## Module A — Assignment understanding and rubric generation

Extract:
- Assignment title and instructions.
- Question and subquestion boundaries.
- Marks per question.
- Text, equations, tables, and embedded figures.
- Reference answer or marking scheme, if supplied.

If no rubric exists, an LLM may propose:
- Criteria and mark allocation.
- Expected concepts.
- Full-credit and partial-credit conditions.
- Common misconceptions.
- Acceptable alternative methods.
- Critical errors.

The generated rubric must be editable and approved by the instructor before grading. The LLM must not silently invent the instructor's marking policy.

## Module B — Rubric representation

Each criterion should contain:
- Criterion ID.
- Criterion description.
- Maximum marks.
- Expected concepts or steps.
- Evidence requirements.
- Partial-credit rules.
- Acceptable alternatives.
- Critical-error rules.
- Question type.
- Optional reference answer.

Rubrics should be stored in structured JSON/JSONB-compatible form.

## Module C — PDF processing and OCR

Suggested tools:
- PyMuPDF: PDF text, page metadata, embedded images, rendering.
- PaddleOCR: printed OCR experiments.
- TrOCR or another suitable handwriting recognition model: handwriting experiments.
- OpenCV: preprocessing, deskewing, thresholding, cropping.
- Math OCR tool/model: mathematical expression recognition.
- Table extraction library as needed.

OCR and document extraction are preprocessing tasks; they are not the core grading model. Evaluate OCR quality separately because OCR errors can propagate into grading.

## Module D — Question-wise answer segmentation

Identify answers even when:
- A question continues across pages.
- A student answers questions out of order.
- Question numbering is inconsistent.
- A response contains diagrams or equations between text paragraphs.

Use question-number/layout cues plus semantic matching. Preserve page and bounding-box references for evidence.

## Module E — Hybrid grading engine

Responsibilities must be clearly separated:

| Component | Responsibility | Marking role |
|---|---|---|
| Trained DL model | Evaluate answer against rubric | Primary learned scorer |
| LLM | Propose rubrics and verbalize evidence-based feedback | Not the independent final scorer |
| SymPy / numerical tools | Verify mathematical expressions and calculations | Supplies deterministic evidence |
| Code execution | Run controlled programming test cases | Supplies deterministic evidence |
| OCR | Extract content | No mark assignment |
| Instructor | Review and finalize | Final authority |

An explanation generated after a score is not automatically faithful. The explanation must be generated from the actual rubric criterion, model output, verification result, and cited submission evidence. Never invent evidence.

## Module F — Reporting and analytics

Use Pandas/OpenPyXL for Excel and ReportLab for PDF reports. Ensure exported totals match the stored criterion-level marks and that rounding rules are explicit.

# 9. Proposed Deep Learning Architecture

The research model should be small enough to train and evaluate within the available compute budget.

## 9.1 Initial architecture candidates

| Component | Candidate | Purpose |
|---|---|---|
| Text encoder | TinyBERT or MiniLM | Encode question, rubric, and student answer |
| Visual encoder | MobileNetV3-Small | Encode selected page crops/diagrams |
| Fusion | Feature concatenation initially; attention-based fusion as an experiment | Combine modalities |
| Scoring head | MLP regression or ordinal classification head | Predict criterion-level score |
| Calibration | Temperature scaling or another validation-fitted calibration method | Improve confidence reliability |

These are candidate architectures, not mandatory final choices. Verify model licenses and parameter counts.

## 9.2 Model input

A model example should include:
- Question text.
- Rubric criterion text.
- Student answer text.
- Optional answer image/crop.
- Optional extracted equation or structured representation.
- Criterion maximum marks.

## 9.3 Model output

For each criterion:
- Predicted score or score category.
- Confidence/uncertainty estimate.
- Optional predicted misconception class.
- Supporting evidence references, supplied by the processing/evidence layer.

For normalized regression:
`marks_awarded = predicted_normalized_score * criterion_max_marks`

For discrete marking, consider ordinal classification. Compare output formulations empirically.

## 9.4 Multimodal representation

Text:
`h_text = TextEncoder(question, rubric, answer)`

Visual:
`h_visual = VisualEncoder(answer_crop_or_diagram)`

Fusion:
`h_fused = Fusion(h_text, h_visual)`

Scoring:
`predicted_score = ScoringHead(h_fused)`

Start with concatenation as a simple baseline. Evaluate attention-based fusion as a controlled alternative.

## 9.5 Avoid overclaiming

A lightweight image encoder does not automatically understand arbitrary diagrams. Restrict diagram experiments to selected structures and evaluate them against annotated examples. For unsupported diagrams, request instructor review.

# 10. Question-Type Handling

## 10.1 Theory

Example: “Explain the difference between CNN and RNN.”

Evaluate:
- Required concept coverage.
- Semantic correctness despite different wording.
- Completeness.
- Misconceptions.
- Relevance to the question.

Primary method: rubric-conditioned text encoder and scoring head, supported by evidence extraction.

## 10.2 Mathematics

Example: derive a gradient or solve a numerical problem.

Pipeline:
1. Extract text and equation images.
2. Apply math OCR where needed.
3. Segment solution steps.
4. Compare steps against rubric expectations.
5. Use SymPy or numerical checks where expressions can be parsed.
6. Award method and result marks separately where rubric allows.
7. Account for error propagation: a later step may deserve method credit even if it uses an earlier incorrect value.

Do not use exact string matching for equivalent mathematical expressions.

## 10.3 Programming

Example: implement a binary search tree.

Pipeline:
1. Extract code from text or code blocks.
2. Preserve formatting where possible.
3. Parse/compile in a controlled sandbox.
4. Run instructor-approved test cases.
5. Evaluate complexity and explanation criteria separately.
6. Never execute untrusted student code directly on the host machine. Use a restricted sandbox with resource and network limits.

For the semester version, keep programming evaluation limited to safe test execution and rubric-based criteria.

## 10.4 Diagrams

Example: draw and label a neural network.

Evaluate selected properties:
- Presence of expected components.
- Labels.
- Connections or topology.
- Directionality where relevant.
- Basic structural correctness.

Use image extraction, OpenCV, and a lightweight visual model where appropriate. A human-review path is required for ambiguous or unsupported diagrams.

# 11. Dataset Strategy

This is a critical project risk. A grading model requires examples of student answers with human-assigned marks.

## 11.1 Data sources

Prioritize:
1. Anonymized university assignments and submissions, with instructor permission.
2. Public educational datasets with suitable licenses and relevant labels.
3. Manually annotated answer-criterion examples.
4. Synthetic examples for controlled testing and augmentation only.

Do not represent synthetic marks as genuine human judgments. Do not use student data without permission and appropriate anonymization.

## 11.2 Dataset schema

Suggested fields:

| Field | Meaning |
|---|---|
| assignment_id | Assignment identifier |
| question_id | Question identifier |
| student_id | Anonymized student identifier |
| question_text | Original question |
| rubric_criterion_id | Criterion being evaluated |
| rubric_criterion | Criterion description |
| maximum_marks | Criterion maximum |
| answer_text | Extracted answer |
| answer_image_path | Optional page crop |
| answer_type | Theory/math/code/diagram |
| human_marks | Human-assigned criterion marks |
| human_feedback | Human explanation, if available |
| page_number | Evidence page |
| evidence_region | Bounding box or region reference |
| annotator_id | Human annotator identifier |
| adjudicated | Whether disagreements were resolved |

## 11.3 Initial data target

Proposed planning target: 200–500 human-annotated answer–criterion examples, spanning multiple questions and students, with some typed and handwritten examples and a smaller number of selected diagrams.

This is only an initial target. It may be insufficient for generalization. Report the actual dataset size, label quality, subject coverage, and limitations honestly.

## 11.4 Annotation protocol

- Create a written annotation guide.
- Ask qualified human graders to assign criterion-level marks.
- Where possible, obtain two independent ratings for a subset.
- Resolve disagreements through adjudication.
- Record the rubric version used.
- Preserve the original answer and evidence.
- Measure inter-rater agreement where feasible.

## 11.5 Data splitting and leakage prevention

Proposed initial split:
- 70% training.
- 15% validation.
- 15% in-distribution test.

Create an additional shifted test set that is isolated from training, model selection, and tuning.

Split by assignment and preferably by student, not randomly by individual page or answer fragment. Avoid near-duplicate answers leaking across partitions.

The shifted test set must not be used for training or tuning and should be reported once, as required by the course brief.

# 12. Experimental Plan

## 12.1 Baseline

Train a text-only baseline:
- TinyBERT or MiniLM encoder.
- Question/rubric/answer representation.
- Regression or ordinal scoring head.
- Fixed train/validation/test split.
- Reproducible seeds and saved configuration.

Evaluate on both in-distribution and shifted data.

## 12.2 Four controlled ablations

The course requires at least four controlled ablations, one factor changed at a time, and mean ± standard deviation over at least three seeds.

| Experiment | Baseline | Variant | Research question |
|---|---|---|---|
| 1 | TinyBERT | MiniLM | Which text encoder performs better under the same setup? |
| 2 | Text-only | Text + image | Does visual input improve evaluation? |
| 3 | Concatenation fusion | Attention-based fusion | Does attention fusion help? |
| 4 | Standard loss | Class/score-weighted loss | Does weighting improve performance on underrepresented or costly errors? |

Keep other factors fixed. Use identical data partitions and seeds. Document any unavoidable differences.

## 12.3 Loss and regularization

Candidate losses:
- MSE or MAE for normalized score regression.
- Ordinal/cross-entropy loss for discrete score levels.
- Weighted loss when score categories or error types are imbalanced.

Candidate regularization:
- Weight decay.
- Dropout.
- Early stopping based on validation only.
- Appropriate text/image augmentation.

Justify the chosen loss and augmentation based on the data and target formulation.

## 12.4 Metrics

Use metrics appropriate to the output:
- MAE: average absolute mark error.
- RMSE: emphasizes larger errors.
- Quadratic weighted kappa: agreement for ordinal marks.
- Pearson correlation: association between human and model marks.
- Macro F1 and macro recall: only when defining discrete grading classes.
- ECE: calibration.
- Coverage and risk among automatically accepted evaluations: rejection performance.
- Model parameter count, memory, and inference latency.

Report metrics by question type where sample size permits.

# 13. Optimization Under Constraint

The course requires at least two efficiency strategies.

Recommended:
1. **Quantization:** compare lower-precision inference with the original model.
2. **Knowledge distillation:** train a smaller student model to approximate a larger teacher.

Other possible options if appropriate:
- Smaller backbone search.
- Pruning.
- LoRA/parameter-efficient fine-tuning.

Measure:
- Model size.
- Parameter count.
- Inference latency.
- Memory use.
- Grading metrics before and after optimization.

Plot performance against model size or inference time. Explain dominated designs and the final trade-off.

# 14. Robustness, Calibration, Explainability, and Failure Analysis

## 14.1 Robustness tests

| Test | Perturbation |
|---|---|
| Blur | Blurred scanned page |
| Compression | Low-quality PDF/image |
| OCR noise | Character substitutions and recognition errors |
| Paraphrase | Semantically equivalent answer wording |
| Truncation | Missing answer content |
| Handwriting shift | Different handwriting styles |
| Modality removal | Missing diagram/image |
| OOD | Unseen question or assignment format |

Quantify performance degradation relative to the clean test set.

## 14.2 Calibration and rejection

- Generate reliability diagrams.
- Calculate ECE.
- Fit calibration only using validation data.
- Select a confidence/rejection threshold using validation data.
- Route low-confidence or unsupported answers to instructor review.
- Report the trade-off between automatic coverage and grading risk.

Do not interpret a raw model softmax score as calibrated confidence without testing.

## 14.3 Explainability

Potential methods:
- Token attribution for text.
- Grad-CAM for visual regions.
- Attention visualization as an exploratory diagnostic, not proof of causality.
- Evidence spans and page references.
- Criterion-level decision records.

A mark deduction should point to a specific rubric criterion and evidence from the student's answer. The generated prose must not fabricate a reason.

## 14.4 Five required failure cases

At minimum, investigate:
1. A correct alternative solution incorrectly marked wrong.
2. A diagram with correct structure but unusual layout.
3. Handwriting incorrectly recognized by OCR.
4. A partially correct numerical solution receiving too little credit.
5. A model confidently assigning incorrect marks to an unfamiliar answer.

For each case, document:
- Input and expected outcome.
- Actual outcome.
- Root cause.
- Impact.
- Proposed mitigation.
- Whether the mitigation was tested.

# 15. Confidence and Human Review Design

The system must not automatically finalize uncertain grades.

Possible review triggers:
- Low calibrated confidence.
- Poor OCR confidence or unreadable handwriting.
- Missing question segmentation.
- Unsupported diagram type.
- Conflict between model score and deterministic verification.
- Mathematical parsing failure.
- Out-of-distribution input.

Store both the AI-proposed result and instructor-finalized result. The instructor must be able to override criterion marks and provide a correction reason.

# 16. Proposed Technology Stack

| Layer | Proposed technology |
|---|---|
| Frontend | React + Tailwind CSS, or Streamlit for a faster prototype |
| Backend | Python + Flask |
| Deep Learning | PyTorch |
| NLP | Hugging Face Transformers |
| Computer vision | Torchvision + OpenCV |
| OCR | PaddleOCR / TrOCR |
| PDF | PyMuPDF |
| Mathematics | SymPy |
| Programming checks | Restricted sandbox and test runner |
| Database | PostgreSQL |
| File storage | Local storage initially |
| Reports | Pandas + OpenPyXL + ReportLab |
| Experiment analysis | Scikit-learn + Matplotlib |
| Training | Google Colab / Kaggle free-tier GPU or institute lab |

Use pretrained models only after checking and documenting their source and license. Do not assume an external LLM API is free, available, or permitted; make the integration configurable and keep the core evaluation experiment reproducible without depending on a paid API.

# 17. Database Design

Suggested core entities:
- assignments
- questions
- rubric_versions
- rubric_criteria
- students
- submissions
- extracted_pages
- extracted_answers
- evaluations
- evaluation_evidence
- instructor_reviews
- audit_logs
- model_versions

Illustrative SQL starter schema:

```sql
CREATE TABLE assignments (
    id SERIAL PRIMARY KEY,
    title VARCHAR(255),
    assignment_file TEXT,
    total_marks FLOAT,
    status VARCHAR(30)
);

CREATE TABLE questions (
    id SERIAL PRIMARY KEY,
    assignment_id INT REFERENCES assignments(id),
    question_number VARCHAR(20),
    question_text TEXT,
    max_marks FLOAT,
    question_type VARCHAR(50)
);

CREATE TABLE rubric_criteria (
    id SERIAL PRIMARY KEY,
    question_id INT REFERENCES questions(id),
    criterion TEXT,
    max_marks FLOAT,
    expected_concepts JSONB
);

CREATE TABLE students (
    id SERIAL PRIMARY KEY,
    student_identifier VARCHAR(100) UNIQUE
);

CREATE TABLE submissions (
    id SERIAL PRIMARY KEY,
    assignment_id INT REFERENCES assignments(id),
    student_id INT REFERENCES students(id),
    pdf_path TEXT,
    status VARCHAR(30)
);

CREATE TABLE evaluations (
    id SERIAL PRIMARY KEY,
    submission_id INT REFERENCES submissions(id),
    question_id INT REFERENCES questions(id),
    criterion_id INT REFERENCES rubric_criteria(id),
    awarded_marks FLOAT,
    confidence FLOAT,
    evidence JSONB,
    justification TEXT,
    review_required BOOLEAN DEFAULT FALSE
);
```

This is a starting point, not a complete production schema. Add rubric versioning, original and final marks, reviewer identity, timestamps, model version, and audit history before relying on it.

# 18. Proposed Repository Structure

```text
GradeAI/
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   └── services/
│   └── package.json
│
├── backend/
│   ├── app.py
│   ├── routes/
│   ├── services/
│   │   ├── assignment_parser.py
│   │   ├── submission_parser.py
│   │   ├── ocr_service.py
│   │   ├── rubric_generator.py
│   │   ├── grading_service.py
│   │   ├── math_verifier.py
│   │   └── report_generator.py
│   └── database/
│
├── deep_learning/
│   ├── dataset/
│   ├── preprocessing/
│   ├── models/
│   │   ├── text_encoder.py
│   │   ├── visual_encoder.py
│   │   ├── fusion_model.py
│   │   └── scoring_head.py
│   ├── training/
│   ├── evaluation/
│   ├── explainability/
│   └── optimization/
│
├── experiments/
│   ├── baseline/
│   ├── ablations/
│   ├── robustness/
│   ├── calibration/
│   └── results/
│
├── reports/
│   ├── model_card.md
│   └── ieee_report/
│
├── sample_data/
├── requirements.txt
└── README.md
```

# 19. Implementation Roadmap

**Time available at planning:** 30 November to 18 December 2026.  
**Deadline:** 18 December 2026.  
This is an aggressive 18-day plan. It assumes data collection begins immediately and tasks can be parallelized. Reduce scope rather than fabricate results if the schedule slips.

| Dates | Focus | Tasks | Deliverable |
|---|---|---|---|
| Nov 30 – Dec 1 | Foundation | Requirements, dataset schema, sample assignments, human annotation plan, repository and environment | Requirements and initial data |
| Dec 2 – Dec 4 | Document processing | PDF extraction, OCR experiments, handwriting trials, question segmentation, rubric generation | Assignment/submission processor |
| Dec 5 – Dec 7 | Baseline model | Annotate data, train text baseline, criterion-level scoring, baseline evaluation | Reproducible baseline |
| Dec 8 – Dec 10 | Multimodal model | Visual encoder, fusion, scoring head, mathematical verification, baseline comparison | Multimodal grading engine |
| Dec 11 – Dec 12 | Experiments | Four ablations, three seeds, quantization, distillation, latency/size analysis | Experiment results |
| Dec 13 – Dec 14 | Trust and robustness | Shifted evaluation, perturbation tests, calibration, rejection, explainability, five failure cases | Robustness analysis |
| Dec 15 – Dec 16 | Prototype | Connect interface/backend, batch evaluation, reports, marksheet, human review | End-to-end demo |
| Dec 17 | Submission preparation | IEEE report, model card, reproducibility checks, viva preparation | Final submission package |
| Dec 18 | Deadline | Submit | Final |

## 19.1 Critical path

The most important dependency chain is:

1. Obtain usable human-graded examples.
2. Define a stable criterion-level annotation format.
3. Train and evaluate a baseline.
4. Add multimodal input only after the baseline pipeline works.
5. Run the required experiments.
6. Integrate the trained model into the demo.
7. Complete the report and model card.

Do not spend the first week polishing the frontend while the dataset and baseline remain unresolved.

# 20. Final Deliverables Checklist

The official AI341 brief lists these deliverables:

1. Requirements specification with ranked, conflicting targets.
2. Data analysis and baseline (in-distribution vs shifted).
3. Ablation and efficiency study analysis.
4. Robustness, calibration, OOD, and failure-case analysis.
5. Working prototype with demo.
6. Model card and trade-off justification.
7. Technical report, maximum 12 pages, IEEE format.
8. Individual viva and contribution statement.

The assessment rubric allocates:
- 10 marks: problem choice, requirements, and analysis.
- 15 marks: data analysis and baseline.
- 20 marks: model design and ablations.
- 10 marks: optimization and Pareto analysis.
- 20 marks: robustness, calibration, and failure analysis.
- 10 marks: prototype and model card.
- 15 marks: report quality and viva.

Marks reward quality of reasoning and evidence, not merely reaching numeric targets.

# 21. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Not enough human-graded data | Narrow the research claim; annotate a smaller high-quality dataset |
| Inconsistent human labels | Annotation guide, multiple raters on a subset, adjudication |
| OCR errors | Preserve page images, measure OCR quality, route uncertain cases to review |
| Handwriting too difficult | Limit supported handwriting conditions and state limitations |
| Diagram scope too broad | Evaluate selected diagram categories only |
| LLM/API unavailable or costly | Keep LLM integration optional; use local/reproducible core model |
| Model too large | Lightweight encoders, quantization, distillation |
| Data leakage | Split by assignment/student; isolate shifted test set |
| Unfaithful explanations | Generate explanations from recorded criterion decisions and evidence |
| Unsafe student code | Execute only in restricted sandbox |
| Schedule slippage | Prioritize baseline, experiments, and minimum working demo over cosmetic features |

# 22. Model Card Outline

The final model card should include:
- Model name and version.
- Intended use.
- Out-of-scope use.
- Training data sources and licenses.
- Dataset size and splits.
- Architecture and parameter count.
- Training details and seeds.
- Evaluation metrics.
- In-distribution and shifted performance.
- Calibration and rejection behavior.
- Known limitations.
- Failure cases.
- Privacy and ethical risks.
- Human oversight requirements.

# 23. Instructions for the Downstream Agent

You are assisting with the implementation and research of **GradeAI**, an AI341 Deep Neural Networks semester project at GIKI, due **18 December 2026**.

Follow these instructions:

1. Treat this document and the official AI341 project brief as the project requirements.
2. Keep the research contribution central: implement and evaluate a real trainable Deep Learning grading model. Do not reduce the project to an LLM API wrapper.
3. Do not invent datasets, labels, results, metrics, citations, licenses, or completed work.
4. Clearly label all proposed targets and architecture choices until validated.
5. Begin by inspecting available project files and determining what already exists before creating or overwriting files.
6. First establish the dataset schema, annotation process, leakage-safe split, and a minimal text-only baseline.
7. Keep the shifted test set isolated. Never use it for training, model selection, or tuning; report it once.
8. Implement experiments as reproducible scripts/notebooks with fixed seeds, saved configurations, and recorded dependencies.
9. Run at least four single-factor ablations over at least three seeds, and report mean ± standard deviation.
10. Compare at least two efficiency strategies and measure model size and inference time.
11. Include robustness tests, calibration, a rejection mechanism, explainability, and at least five documented failure cases.
12. Preserve original PDFs and page images alongside extracted text and evidence coordinates.
13. Keep LLM assistance separate from the trained scorer. Rubric generation must be instructor-approved, and feedback must be grounded in actual evidence.
14. Use safe execution isolation for student programming submissions.
15. Build the smallest end-to-end working demo that demonstrates the trained model, confidence/rejection, and useful grading output.
16. Keep the code understandable and explainable to undergraduate team members preparing for an individual viva.
17. Prefer incremental, testable changes. Document setup commands and how to reproduce each result.
18. If time is insufficient, narrow the supported research scope honestly rather than fabricating performance or claiming unsupported generality.
19. Disclose AI coding-assistant use as required by the course.
20. Before making a major architectural change, explain which AI341 requirement it serves and what trade-off it introduces.

## Immediate next actions

1. Inspect the available repository and development environment.
2. Identify whether any assignment PDFs, reference solutions, student submissions, or human marks are available.
3. Create the dataset/annotation schema and a small data inventory.
4. Confirm the smallest feasible research task and baseline.
5. Implement PDF text extraction and answer/criterion data preparation.
6. Train and evaluate the first baseline before expanding the application.

---

**End of project specification.**
