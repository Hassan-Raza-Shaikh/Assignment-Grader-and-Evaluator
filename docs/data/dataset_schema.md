# Dataset schema

Every data source (public dataset, GIKI annotations, synthetic) is converted into one table with
**one row per answer × rubric criterion**. Stored as Parquet/CSV under `data/processed/`.
The column list is mirrored in code in `src/gradeai/data/schema.py`. Keep the two in sync.

| Column | Type | Required | Meaning |
|---|---|---|---|
| `example_id` | str | yes | Unique row id: `<source>:<question_id>:<student_id>:<criterion_id>` |
| `source` | str | yes | Dataset name, e.g. `mohler2011`, `giki_ai341`, `synthetic` |
| `is_synthetic` | bool | yes | True for generated examples. Never report these as human judgements |
| `assignment_id` | str | yes | Assignment (or dataset "set/prompt") identifier |
| `question_id` | str | yes | Question identifier, unique within the source |
| `student_id` | str | yes | Anonymised student id |
| `question_text` | str | yes | Question as shown to students |
| `answer_type` | str | yes | `theory` / `math` / `code` / `diagram` |
| `rubric_criterion_id` | str | yes | Criterion id (use `C1` when the source has one holistic score) |
| `rubric_criterion` | str | yes | Criterion description |
| `reference_answer` | str | no | Model answer, if available |
| `max_marks` | float | yes | Criterion maximum |
| `answer_text` | str | yes | Student answer (extracted / OCR'd / original) |
| `answer_image_path` | str | no | Relative path under `data/` to a page crop |
| `human_marks` | float | yes | Human-assigned marks for this criterion |
| `score_level` | int | yes | Ordinal level derived from `human_marks / max_marks` (D3) |
| `human_feedback` | str | no | Human explanation, if available |
| `page_number` | int | no | Evidence page (PDF sources) |
| `evidence_region` | str | no | Bounding box `x0,y0,x1,y1` in PDF points |
| `annotator_id` | str | no | Who graded it |
| `second_rater_marks` | float | no | For inter-rater agreement on the double-rated subset |
| `adjudicated` | bool | no | Disagreement resolved |
| `rubric_version` | str | no | Version of the rubric used |
| `split` | str | after split | `train` / `val` / `test` (`shifted` rows live in a separate file) |

## Splitting rules

- Split by `question_id` (all answers to a question stay in one split) with `gradeai.data.splits.group_split`.
- 70 / 15 / 15 train / val / test, fixed seed, saved to `data/splits/split_seed<k>.csv`.
- The shifted set is built **before** any training and saved to `data/shifted_test/`. It must contain
  questions (ideally a source or format) unseen in train/val/test.
- Check for near-duplicate answers across splits before freezing the split.
