# Data inventory

Record every dataset actually used: where it came from, licence, version, size, and how it was used.
Nothing below has been downloaded or verified yet. **Check each licence and access condition before use**
and write the result in the table.

## Candidate public datasets (unverified)

| Dataset | What it is | Why it might fit | Check before use |
|---|---|---|---|
| Mohler et al. 2011 (Texas short-answer) | CS data-structures course, short answers with 0–5 scores from two graders, reference answers | Closest domain (CS), numeric partial credit | Licence, download location, exact size |
| SemEval-2013 Task 7 (SciEntsBank, Beetle) | Science answers with categorical labels; official *unseen answers / unseen questions / unseen domains* test splits | Ready-made distribution-shift splits | Licence; labels are categorical (2/3/5-way), not marks |
| ASAP-SAS (Kaggle, Hewlett Foundation 2012) | Short answers to 10 prompts, scored 0–2 or 0–3 | Large, ordinal, good for baseline + ablations | Kaggle competition-data terms; school-level not university |
| SAF: Short Answer Feedback (Filighera et al., 2022) | Communication-networks answers with scores and written feedback | University CS level; human feedback for the feedback module | Licence; English vs German subsets |
| IAM Handwriting Database | Handwritten English lines | Handwriting OCR evaluation (preprocessing, not grading) | Registration and non-commercial terms |
| CROHME | Handwritten maths expressions | Maths OCR evaluation | Licence and format |

## Proposed use (see DECISIONS.md D4)

- **Train / val / in-dist test:** one or two of the short-answer sets, split by question.
- **Shifted test:** unseen questions (SemEval "unseen questions" style) and/or a different dataset,
  plus any GIKI data. Frozen before training.
- **Multimodal subset:** a small, clearly described set of page crops (diagrams, handwritten maths),
  from GIKI data with permission or rendered from typed answers with handwriting-style fonts
  (rendered data must be labelled synthetic).

## Datasets in use

| Name | Source URL | Licence (verified?) | Version / date / checksum | Rows | Used for |
|---|---|---|---|---|---|
| _none yet_ | | | | | |

## GIKI data

| Item | Status |
|---|---|
| Permission obtained from | _pending_ |
| Anonymisation method | _pending_ |
| Number of submissions / answers / criteria | _pending_ |
| Storage location | `data/raw/giki/` (git-ignored) |
