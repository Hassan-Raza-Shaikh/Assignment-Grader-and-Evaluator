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

## D7: Fine-tuned encoder family on the Apple GPU (alongside the frozen D6 family)
Accepted · 2026-12-04

**Decision:** Re-run the baseline, the 4 ablations (3 seeds each), INT8 quantization and TinyBERT
distillation with the pretrained encoders trained end-to-end (`freeze_backbone: false`). Configs live in
`configs/finetune_base.yaml` + `configs/experiments/finetune/*_ft.yaml`; each ablation still changes one
key. Encoders use `backbone_lr: 2e-5` and the new fusion/head layers keep `lr: 1e-3`
(`gradeai.training.optim.build_optimizer`). 10 epochs, patience 3, batch 16. Runs on CUDA, Apple MPS or
CPU via `gradeai.utils.device.get_device()`. Runner: `scripts/run_finetune_experiments.py`; summaries in
`experiments/results/summary/finetune/`. The frozen D6 results are kept unchanged for comparison.

**Why:** D6 froze the encoders only because CPU fine-tuning took 9.3 h per run, and said to fine-tune on
a GPU. Frozen-family test QWK was 0.14–0.19, well below the QWK ≥ 0.75 target; domain-adapting the
encoders is the obvious next lever (model design, 20 marks). On an M1 Pro GPU one fine-tuning epoch took
~100 s (text) / ~130 s (text + image) in a smoke test, so the whole family fits in hours.

**Trade-off:** More trainable parameters means more overfitting risk on ~3k training rows, and the
frozen-vs-fine-tuned comparison doubles what the report must explain. Inference cost is unchanged.

## D8: Second look at the shifted test set (fine-tuned family)
Accepted by the project owner · 2026-12-04

**Decision:** At the end of the D7 run, the single best fine-tuned model (chosen by validation QWK only)
is evaluated on the shifted set once. The runner refuses to repeat it if
`summary/finetune/trust_summary.json` exists; every access is in `shifted_access_log.csv`.

**Why / trade-off:** The course rule is one report on the shifted set. The frozen family already used it on
2026-12-03. The project owner chose to also evaluate the fine-tuned model, so this is a second look. The
report must disclose both evaluations, say which model was chosen first, and must not pick the final
model by comparing shifted-set scores.

## D9: Rebuild the grading app around a local vision-language model; trained scorer as second opinion
Accepted by the project owner · 2026-12-07

**Decision:** The instructor-facing app is rebuilt as a new pipeline in `src/gradeai/marking/` with a
new app in `webapp/`. A vision-language model (VLM) running locally through Ollama reads each page
image (handwriting, maths, diagrams), drafts or structures the rubric, transcribes answers per question
part and proposes marks per criterion with a reason that quotes the student's work. A second text-only
pass checks consistency across students for each question. The trained D6/D7 scorer independently scores
every transcribed answer, and any large disagreement is flagged for the instructor. Input is a folder,
scanned recursively. Output is an Excel workbook with marks, per-criterion deductions with reasons, and
flags. Candidate local models: `qwen3-vl:8b`, `mistral-small3.2:24b`, `qwen3-vl:30b`, compared on the same
batch. The old `app/` prototype stays in the repository but is no longer the main app.

**Why:** Real submissions are handwritten. The old pipeline needed a PDF text layer (no OCR was
installed, and OCR handles handwriting poorly), and the trained scorer alone gives near-constant marks
(test QWK 0.12–0.19), so the app could not grade real work. The owner's goal is an app that does what
their manual VLM grading chat does. Student data must not leave this computer, so the VLM runs locally
rather than through a cloud API (CLAUDE.md rule 6).

**Course requirement served:** prototype (spec §20, 10 marks), handwriting input, grounded explanations
(rule 8), and keeping the trained model in the loop as the research component (rule 2). The trained
model is now a checker rather than the sole marker. The report must say this plainly and compare the two.

**Trade-off:** This departs from rule 2 as written ("the trained scorer produces marks"). The owner chose it
knowing the course risk; the viva answer is that the neural-network research (ablations, calibration,
efficiency, robustness) is unchanged and the trained scorer is used as an independent check. A local
VLM is weaker and slower than a cloud model, so more items will be sent to review. VLM marks are not
deterministic across models, so every result records which model produced it.

**Addendum 2026-12-08 (model choice and moderation filter):** Default model is `qwen3-vl:8b-instruct`.
The default `qwen3-vl` tags are "thinking" variants that ignore `think:false`; they returned empty replies
and once stalled for about an hour, so only the `-instruct` tags are used. On the synthetic batch (16 parts,
`experiments/results/summary/vlm_comparison/samples.csv`) the 8b-instruct model had the lowest mark error
(MAE 0.062) at 52.5 s/page; `qwen3-vl:30b-a3b-instruct` had MAE 0.125 at 43.6 s/page (faster, needs about
19 GB of memory); `mistral-small3.2:24b` had MAE 0.781 at 422.5 s/page, but that run swapped memory because
the 30b model was still loaded and several pages failed, so its row is not a fair measure (see the second
addendum). The 30b model listed almost every student as a
moderation "issue" while calling the mark fair, so a moderation issue now needs a suggested mark and is
kept only if that mark differs by at least max(0.5, 10% of the question). The trade-off: the 30b moderator
now raises no flags on this batch, so it relies on the second-opinion and low-confidence flags. Synthetic
results only; the choice must be re-checked on real handwriting.

**Addendum 2026-12-08 (messy folders, incomplete students):** Real folders arrive messy, so a synthetic
"messy" batch (`scripts/make_messy_batch.py`: 9 students; three students in one scanned PDF, two students'
photos loose in one folder, iPhone HEIC, EXIF-rotated and sideways pages, an unlabeled continuation, a
blank page, a faint unnamed script, junk files) was added. Three changes came from it. (1) A file is split
into several students wherever a page shows a clearly different name or roll number
(`grader.split_by_identity`); the split is flagged so the instructor can check it. (2) Text at the top of a
page with no question label is joined to the question the previous page ended on (`continuation` field,
prompt v3). (3) If the model cannot read a page after three tries, the student is marked INCOMPLETE (red row
in Excel, no feedback PDF) and the Review tab offers "Retry unread pages", instead of silently giving 0
marks. Before grading, other loaded models are unloaded, because two large models at once made a 32 GB
machine swap (this is what distorted the Mistral timings). Results (`summary/vlm_comparison/messy.csv`, 36
parts): 8b-instruct 91.7% exact, MAE 0.069, 44.3 s/page, 9/9 students found; 30b-a3b-instruct 94.4%, MAE
0.056, 35.5 s/page, 9/9; Mistral 55.0%, MAE 0.6, found 6 students (timing distorted by swapping). Course
requirement: robustness and failure analysis (spec §20, 20 marks) and the prototype (10 marks). Trade-off: a
student who writes a different name on a later page would be split wrongly; the identity flag is the
safeguard. Known gap seen on both batches: both Qwen models gave full method marks for a bare "x = 5" with no
working, and no flag caught it. Synthetic data only.

## D10: Replace the Streamlit marking screens with a local FastAPI server and a React front end
Accepted · 2026-12-08 (the user approved the rebuild for day-to-day use)

**Decision:** Keep `src/gradeai/marking/` exactly as the marking engine. Add `src/gradeai/api/`, a small
FastAPI server that wraps it (rubrics, folder scan, background grading jobs, review, exports), and
`frontend/`, a React + TypeScript + Tailwind single-page app that the server also serves. One command
(`python scripts/serve.py`) starts both on `127.0.0.1` only. The Streamlit app (`webapp/app.py`) stays
until the new app has every feature, then becomes a fallback.

**Why (requirement):** The prototype deliverable (spec §20, 10 marks) and the team's goal of an app
instructors can use every day. Streamlit reruns the whole script on each click, so long grading runs block
the page, a browser refresh loses state, and a side-by-side review screen (page image, transcription,
marks, flags, keyboard navigation) is not practical. A real API also makes the engine testable without a UI.

**Reliability built in:** one grading job at a time, run in a background thread and saved to disk
so a closed tab or a server restart does not lose it (an interrupted job can be resumed; finished pages
come from the cache); results files are written atomically; mutating requests need a custom header and
the server only answers to `localhost`/`127.0.0.1` host names, so a web page the instructor happens to
have open cannot send requests to it; images are served only from inside `data/marking/`.

**Trade-off:** A second language (TypeScript) in the repo, and more code for the team to defend in the
viva. Kept small on purpose: plain React state and `fetch`, no state-management library, components
written by hand with Tailwind classes. The built front end is committed under `src/gradeai/api/static/`
so the app runs from a clean clone without Node; `npm run build` regenerates it.

**Found while testing (2026-12-08):** removing a batch used to move it into the fixed `data/marking/trash`
whatever work folder the app was started with; the trash is now next to the batch's own `runs/` folder
(caught by `tests/test_api.py`). Saving or confirming a student's name now clears that student's
"check who this is" flags, since a person has checked; the change itself stays in the log. The review
list keeps the order it had when the batch was opened, so clearing a flag does not move the student
on screen.

## D11: Rename the project from GradeAI to Classify
Accepted · 2026-12-08 (the user's choice of name)

**Decision:** Every name a person sees becomes Classify: the web app, the Streamlit screens, README,
CLAUDE.md, the requirements spec, the model card, the rubric schema title, report and plot titles, and the
app's request header (`X-Classify`). The Python package stays `gradeai` (and so do `GRADEAI_ALLOW_SHIFTED`,
`data/` paths and the browser's saved-draft key). `docs/project_spec.md`, the plan PDF and dated log
entries keep the old name because they record what was written at the time.

**Why (requirement):** Presentation of the prototype and report (spec §20). Renaming the package would
change every import and the module paths stored with past runs in `experiments/results/`, which would hurt
reproducibility (CLAUDE.md rule 5) for no visible gain.

**Trade-off:** Two names in the repo. README and CLAUDE.md say so in their first lines.


## D12: Make page reading survive real handwritten scripts
Accepted · 2026-12-09 (found on the first real batch: 6 AI341 Assignment 1 scripts, 59 pages)

**What happened:** Every earlier test used synthetic scripts. On the real batch, `qwen3-vl:8b-instruct`
read page 1 well and then lost most other pages. It transcribed the page correctly and then, instead of
closing the JSON, repeated one line ("= sum Ckm Bmj", "[illegible]", or a sentence in `notes`) until the
3000-token cap: about 3 minutes per attempt, 3 attempts, and the page was still lost (about 8 minutes per
page; the first script would have taken about an hour and stayed incomplete). Ollama also stopped some
replies itself with HTTP 500 "token repeat limit reached", which the app treated as a lost page.

**Decision:**
1. The schema sent to Ollama marks every field required, in order (`llm.strict_schema`), so the model must
   write `answers` before the free `notes` field; short free-text fields have a `maxLength`.
2. Replies are streamed; when the end of the reply becomes one chunk repeated 5+ times (150+ characters),
   the stream is stopped, the repeat is cut off and the JSON is closed (`llm.repeat_start`, `llm.salvage`).
   The kept reply is marked: the last answer is "not fully legible" and the page note says the reply was
   cut, so the instructor sees a flag. A reply that cannot be closed is retried from a clean start.
3. Server errors in the middle of a reply count as one failed attempt, not a lost page.
4. Students write "Problem 2" and then "a)", "b)"; the model copies those bare labels or puts a whole page
   under one label. Answers are split at lines that start with a heading or part label. A bare part takes
   its problem number from the nearest heading above it, else from the model's own label (first version
   took it from the previous page and filed a whole Problem 4 page under 3a, 3b, 3d). The student's own
   leading part label beats the model's ("3d" on "c) ...") . Text before the answer's own label line goes
   to the previous question if that is in the same problem, else it is the new problem's setup. A label
   that jumps back a problem ("1e" right after 2d) is read as the current problem's part, and a heading
   with no part labels gives its text to every part of that problem with a flag
   (`grader.split_labelled`, `grader.assign_answer`).
5. Roll numbers are compared without their labels ("Reg # 2023999" = "2023999"); the label difference
   had split one script into two students (`grader.clean_roll`).
6. A part with no answer of its own is marked against all of its problem's text, with a note telling the
   marker to credit only working for that part, and is flagged (`grader.whole_problem_texts`). Looking at
   the pages showed most "missing" answers were there under a neighbouring label: parts merged into one
   answer, or margin labels misread ("c)" read as "(2)"). Mapping numbered sub-parts "(1), (2)" to letters
   was considered and dropped: on the page that prompted it, the student had written c) and d).

**Rejected:** a repetition penalty (`repeat_penalty` 1.1). It stopped some loops but merged a whole page
into one answer and still looped on 3 of 4 dense pages. Qwen's suggested sampling (temperature 0.7,
presence penalty 1.5) invented matrix entries that were not on the page. The 30B model also cut a page
short and listed every question with empty text, at about 4x the time.

**Why (requirement):** The prototype must work on the real target data (spec §20, prototype; robustness
section), and an honest evaluation needs every page read. Every rule is plain code with a test.

**Trade-off:** A cut reply can miss a line the model would have written after the loop; the flag makes the
instructor check that page. The label rules are heuristics: a student who goes back to an earlier problem
mid-script will be filed under the current one, and the review screen shows the page next to each answer.

**Result on the real batch** (`experiments/results/summary/real_a1/`, content marks /79, 150 parts, 6 students):

| Marker | Part MAE | Exact | Within 0.5 | Mean total error | Answers not found |
|---|---|---|---|---|---|
| Claude by hand (not blind) | 0.050 | 91.3% | 98.7% | -0.25 | 0 |
| Local grader, as run | 0.977 | 44.7% | 56.0% | -19.25 | 28 |
| Same page readings, fixed label code (items 4-5) | 0.713 | 52.7% | 65.3% | -12.67 | 17 |
| Same page readings, plus whole-problem fallback (item 6) | 0.577 | 56.7% | 70.0% | -7.75 | 17 marked by fallback |

The as-run job took 2 h 4 min for 59 pages (40 page/mark replies were cached from earlier attempts). The
grader under-marks every student. After the label fixes, 39 of the 76 marks lost come from 17 answers it
never found: parts the model merged into one answer with no "b)" line (S1's 4b-4d under 4a), sub-parts
numbered "(2)", "(3)" instead of "c)", "d)", and pages cut short by a loop. The other 37 come from answers
it found but marked lower: the 8B model misreads handwritten maths ("z_p^2" as "2p^2", "1/z_j" as "2j") and
then marks the misread text, is stricter than the instructor on presentation criteria, and once claimed the
rubric's formula was wrong. In the other direction it gave full marks on 4b where students never named the
free, summed and fixed indices; it inferred them from the working, which the instructor did not accept.
Of the 52 parts off by 1 mark or more, 36 carried a review flag (51 of the 98 others also did).
The whole-problem fallback (item 6) gave the 17 empty parts 29 marks where the instructor gave 35. It
over-marked 3 of them (+3 on a 4b that never named the indices, +1, +0.5); where the working was really not on the page
(a page cut short by a loop) it gave 0. After it, 45 parts are off by 1 mark or more and 29 of those are
flagged. All three replays use the same 6 scripts the rules were developed on, so they are optimistic;
a held-out set of real scripts is needed for a fair number. Conclusion
for the report: on real handwriting the app proposes marks for an instructor to review; it is not an
unattended marker.

**Second half of D12 (2026-12-09), same 6 scripts:**

7. A page whose reply was cut short by a loop is read again as two halves, split at the emptiest horizontal
   band between 35% and 65% of the page height (`grader.split_page`, `grader.read_page`). Halves go to a
   `halves/` folder so they are never picked up as extra pages. 7 of the 11 halves were cut again, so this
   recovers part of a page, not all of it.
8. Long lines the model repeats more than twice in one answer are dropped and the answer is flagged as not
   fully legible (`grader.drop_repeated_lines`). This catches near-repeats that the exact-repeat cut-off misses.
   The reading prompt now says that part labels are often in the margin, that the question's notation can be used
   to read an unclear symbol (while the student's own mistakes are copied as written), and that the model must
   never comment on the work. This was added after the replays below and is not measured yet.
9. The marking prompt says the answer was machine-read, so a single symbol can be misread (z as 2, ∂ as d), and
   that the expected answer is correct. The marker deducts only for mistakes the student made.
10. Each part gets a risk level from what predicted a wrong mark here (`marking/risk.py`). *High* covers no answer
    of its own, the model unsure, or zero for a written answer: wrong about half the time. *Medium* covers any
    deduction, or hard to read. *Low* is a trained-scorer disagreement or inconsistency flag only: these flags were
    no better than chance on real handwriting, so they no longer raise the level. On the halves replay, parts
    rated high or medium were wrong 34 times in 74, and parts rated low or none were wrong 7 times in 76. The review
    screen lists high-risk parts first, then medium, and each part links to the pages it was read from.
11. Re-marking unreviewed students with the instructor's corrections as examples
    (`review.remark_with_corrections`) was built and tested held out by student (corrections simulated from
    the gradebook). It made marks worse: of the parts it changed, 16 moved away from the instructor's mark and
    7 moved closer; mean part error went from 0.495 to 0.545 (fold 1) and 0.270 to 0.310 (fold 2)
    (`real_a1/corrections_eval.json`). The button is hidden; the endpoint and tests stay so the feature can be
    tried again on new scripts.

| Marker (same page readings unless noted) | Part MAE | Exact | Within 0.5 | Mean total error | Mean abs. total error |
|---|---|---|---|---|---|
| plus halves (item 7) | 0.533 | 58.0% | 72.7% | -6.67 | 6.67 |
| plus tolerant marking prompt (item 9) | 0.420 | 61.3% | 76.0% | -2.17 | 2.50 |

**OCR models compared** (`experiments/results/summary/ocr_compare/`). Seven local readers were run on 7 crops
from 3 scripts. None reliably reads symbols that look like another symbol in that student's hand: the best,
deepseek-ocr, got 8 of 18, against 5 for the current reader. glm-ocr was the fastest and the most complete on
ordinary content, but it returns plain text, not answers by question part. baidu/Unlimited-OCR, built for long
printed documents, invented tables on lined paper. Telling the reader the assignment's notation did not help.
The reader is kept; the misreads are absorbed on the marking side (item 9).

**Still optimistic:** every rule and prompt above was developed on these same 6 scripts. The next batch of real
scripts is the held-out test.

## D13: Fresh end-to-end runs; reading-prompt additions reverted; DeepSeek-OCR hint rejected

**Date:** 2026-12-10. **Serves:** prototype (spec §20, 10 marks) and the evidence rules (CLAUDE.md rules 1 and 10).
**Data:** the same 6 real AI341 scripts as D12 (59 pages, owner's permission, git-ignored `data/`), so every number
here is still on the tuning set. Numbers: `experiments/results/summary/real_a1/metrics.json` (rows `grader_fresh_*`).

1. **Fresh runs instead of replays.** D12's numbers came from replays of cached page readings. A full run reads
   every page again, so the reading prompt and the label code are tested together. With the D12 reading-prompt
   additions (part labels in the margin; "use the question's notation to read an unclear symbol"; no commentary),
   the fresh run was *worse* than the replay: part MAE 0.517 against 0.420, students' totals 5.25 marks low on
   average against 2.17. On one script the reader wrote the question text from its prompt in place of 6 answers
   (all marked 0), and on another it returned only the first line of two long answers.
2. **The two prompt additions are removed.** The reading prompt is back to the one the 0.420 readings came from.
   Fresh run with it (`grader_fresh_D13`): part MAE 0.443, exact 60.7%, within half a mark 74.7%, students' totals
   2.75 marks low on average (mean absolute 2.75). This is the app as it stands for the held-out test. It differs
   from the 0.420 replay only on S5, where the current label code gave the reader a different "previous question"
   hint, so 7 pages were read again (64.0 against 67.5).
   Trade-off: the margin-label line was meant to fix merged parts (D12); it is not tested on its own because
   each full run takes about 2 hours and the two lines were added together.
3. **Question-echo check** (`grader.echoes_question`). A part whose read text is 90% or more question text is flagged
   ("the text read for this part is the question itself"). The 6 echoed parts scored 100% on this measure; no real
   answer in three runs scored above 69%.
4. **DeepSeek-OCR as a reader hint: rejected.** Every page (and half page) was first read by deepseek-ocr (local,
   9-18 s a page), and its text was added to the reading prompt as a hint, with the instruction to trust the image
   where the two disagree (`grader_fresh_D13_deepseek_hint`). It was much worse: part MAE 0.703, students' totals
   11.08 marks low on average, and run time 2 h 49 min against about 1 h 46 min. On whole pages deepseek-ocr invents
   structure (matrices that are not there), and the reader copied its errors instead of checking them: a 2 read as Δ,
   "matrix 1, row 2" as "meeting 1, room 2", and text from parts 3c and 3d filed under 3a and 3b. It also returned
   one roll number as "Key # 2023999", which split that script into three students. The D12 crop comparison (deepseek-ocr
   best on look-alike symbols, 8 of 18) did not carry over to whole pages. Nothing from this experiment is in the
   app.
5. **Roll numbers under another label no longer split a script.** Two pages are the same student when their roll
   numbers share the same run of 5 or more digits, and `clean_roll` drops any label words before such a run
   ("Key # 2023999" → "2023999"). Test added.
6. **Scoring tool for the held-out test** (`gradeai.marking.evaluate`, `scripts/evaluate_marking.py`). It reads a run's
   `results.json` and an instructor-marks CSV (`student,part,marks` or one column per part) and writes anonymised
   metrics (S1, S2, … in sorted key order): part error, totals, missing answers, and how many wrong marks each risk
   level holds. On the D12 replay it reproduces the earlier numbers exactly (MAE 0.420, 36 parts off by 1 or more).
   On `grader_fresh_D13`, parts rated high or medium hold 29 of the 38 parts that are off by 1 mark or more,
   in 69 of 150 parts.
7. **Parts can be marked in parallel** (`GRADEAI_GRADE_WORKERS`, default 1). Results are collected in rubric order,
   so the output does not depend on the setting (test added). Whether it is faster depends on Ollama serving
   parallel requests. Measured on the 32 GB M1 Pro with Ollama's default settings: 12 marking calls took 309 s
   one at a time and 281 s three at a time (about 9% faster), with identical marks. Not worth it here, so the
   default stays 1; a machine whose Ollama serves several requests at once can raise it.
8. Replays and experiment arms are written to `data/marking/experiment_runs/`, which the batch list does not show.
   The New-batch time estimate for the 8B reader now spans synthetic scripts (45 s a page) to the real ones
   (108 s a page, uncached).

9. **Drafting a rubric from a paper now asks for one entry per sub-part.** On the real AI341 paper (4 pages, no
   answer key), the old prompt ("one entry per question or sub-part that receives marks") produced 5 whole-problem
   entries, because marks are printed only per problem, and each entry's text was just the problem's title. The
   marker, the label rules and the risk levels all work per part, so that rubric would have marked whole problems.
   The new prompt asks for one entry per lettered part, with the part's own wording and any values from the
   problem's introduction, and it allows a longer reply (8 min on this paper, against 4 min before). The redraft had
   23 of the 25 parts with the right ids (3d and 3e were missing). It did not keep the printed problem totals:
   almost every part got 5 marks, so the draft totals 120 against the paper's 100. The instructor still has to
   check the parts and set the marks before approving; the draft saves typing, not judgement.

| Fresh run (all 59 pages read again) | Part MAE | Exact | Within 0.5 | Mean total error | Time |
|---|---|---|---|---|---|
| D12 reading-prompt additions | 0.517 | 62.7% | 74.0% | -5.25 | 1 h 46 min |
| Additions removed (app now) | 0.443 | 60.7% | 74.7% | -2.75 | mostly cached |
| Additions removed + DeepSeek-OCR hint | 0.703 | 53.3% | 64.0% | -11.08 | 2 h 49 min |

**Still optimistic:** the reading prompt that was kept is the one the 6 scripts were tuned with. The held-out
scripts are the honest test, scored with `scripts/evaluate_marking.py`.

## D14: Held-out test on 10 real Assignment 2 scripts, then fixes tuned on them

**Date:** 2026-12-11. **Serves:** prototype (spec §20, 10 marks), robustness and failure analysis (20 marks), and the
evidence rules (CLAUDE.md rules 1 and 10). **Data:** 10 real AI341 Assignment 2 scripts (137 pages), processed at the
owner's request, kept in git-ignored `data/`. Numbers: `experiments/results/summary/real_a2/` (anonymised S1..S10).

**Reference marks and rubric.** There is no gradebook for this assignment. Claude wrote the rubric from the paper (no
answer key was given; 28 parts, 100 marks, following the paper's printed group totals) and marked all 10 scripts by
hand, blind to the app's marks (totals 81 to 99.5). The course instructor marks with Claude, which is why the owner
chose this reference, but it is one marker's judgement, not an official grade, and the rubric is the same one the
app marks against.

**Order of work, for honesty.** Before the held-out run only one change was made: dotted part numbers (1.1, 1.2(a),
… 8.3), which Assignment 1 did not have. It was written after looking at the paper and the first page of 2 scripts.
The held-out run then read all 137 pages once. Every later fix came from inspecting that run's page readings on
these same scripts, so the tuned rows below are optimistic.

1. **Dotted part numbers** (`grader.dotted_items`, `_NUM`, `split_labelled`, `match_question`). Labels such as
   '1.2 (a)', '[1.3]', '5.2)', and a dropped dot ('12' for 1.2 when 1.2 exists) map to the right part; 'Problem 6'
   on a dotted paper means its first item.
2. **Held-out result** (`heldout_D14`, 4 h 32 min): part MAE 0.429, 72.1% exact, 84.3% within half a mark;
   students' totals 8.18 marks low on average (mean absolute 8.28). 14 answers were never found (31.5 of the 81.75
   marks lost overall). Of the 43 parts off by 1 mark or more, 38 were rated high or medium risk; no part rated
   "none" (126 parts) was wrong. The worst script (S10, 67 against 90.5) was scanned sideways.
3. **Assembly fixes** found on the readings (each with a test; the 6 Assignment 1 scripts' answers are unchanged):
   the student's own item number at the start of a text wins over the reader's label ('Part 5:' on '5.1: …');
   page continuation goes through the label rules (a '5.3:' continuation was being added to 5.2); circled-number and
   bullet labels continue the current answer (7.4's table rows ②③④ were dropped); a continuation repeating the
   page's answers is used only for its new lines (one page filed everything twice); '4.2 2.' (second point of 4.2)
   maps to 4.2; '6b' inside 6.1 maps to 6.1; the end of 5.1 before '5.2)' stays with 5.1.
4. **Question-echo pieces are dropped at assembly** and flagged once per page. Pages holding only printed plots or code
   screenshots were read as the question list; on one script those texts were appended to all 28 parts. A cut page
   whose top half came back as the question list now keeps the full reading plus the bottom half's new lines.
5. **Sideways scans are turned upright** (`ingest.upright`). Only landscape pages are checked. Each file is turned the
   quarter turn whose lines have the straighter left margin (ink-band statistics, no model). On every real page
   (A1 and A2) only S10's 9 pages were turned, all correctly; two landscape plot pages were left alone.
6. **Gap re-read** (`grader.fill_gaps`). A part not found, with answered parts on both sides, gets the top half of
   the page where the next found part starts read again. The reader skips writing at the top of a page.
7. **Tail re-read** (`grader.fill_tails`). An answer that labels sub-parts but stops before the question's last
   letter, and is the last part on its page, gets the top half of the next page read again with that part named as
   the one continuing. New lines going to that part are kept if they are 40 or more characters, or reach a later
   sub-part. Example: 8.2(c)-(d) at the top of a page was skipped and the reading began at '8.3'. On A2 it recovered
   5 tails (8.2 for three students, 4.3, 6.4) at 13 half-page reads. Re-reading the bottom half of the part's own page
   too was tried and dropped. It mostly re-read known text in other notation (y_hat against ŷ), which passed the
   duplicate check, and once filed 5.1(e) under 5.2.
8. **Retry for criteria the marker left out** (`grade_answer`). 11 criteria in 7 answers came back unassessed and
   scored 0. One retry names every criterion, and only the missing ones are taken from it. It fixed 5 parts
   (one by 4 marks) and made one worse: S7 6.4 went from 3.5, matching the reference, to 6. The net change is
   about 5.5 marks less absolute error.
9. **Bug: flags from reading were thrown away.** Every caller did `trs, _ = transcribe_submission(...)`. Unread pages are
   flagged again by marking, so nothing showed before D14, but the re-read flags never reached the instructor.
   `reread_flags` now keeps them (not the unread-page ones, to avoid duplicates). Test added.
10. **Rejected: zero the marks for sub-parts the answer does not label.** It would have fixed one hallucinated +4 (S10
    5.1(d),(e) credited though absent). On the tuned run it added 23 marks of absolute error, by cutting 14 correct
    parts: students label sub-parts in ways the read text does not keep.

11. **Drafting a rubric from a long paper** (`rubric.draft_rubric`, 10-page A2 paper, no key). The app's first draft had
    39 entries totalling 166 marks against the paper's 100. It included section headings, submission instructions,
    the optional Part 9 (40 marks) and three "why this assignment" claims (30 marks), and it was missing
    6.2, 6.3, 8.1 and 8.2 (22 of 28 items present). Changes: the prompt says to skip text the student does
    not answer and optional parts, and to follow printed group totals; entries with no marks are dropped; each page
    may reply at length. That draft had 32 entries (136 marks, 24 of 28 items), still missing the same four.
    Their pages are dense: the reply ran out before the last items and the cut reply was kept. Asking again for the
    whole page lost them again, and asking for the missing items together found only half. So each item missing
    from the numbering (N.k absent while a later N.j is present) is now asked for on its own, from the page before
    the gap, then the page after. The final draft has all 28 items (39 entries, since some are split by sub-part),
    in 25 min. It still keeps the three "why this assignment" claims (30 marks), and per-part marks often differ
    from the paper's, so the total is 158. The instructor must still delete entries and set marks; the draft now
    saves typing every part, not the judgement.

| A2, 10 scripts | Part MAE | Exact | Within 0.5 | Mean total error | Total MAE | Missing | Off by ≥1 (high/med) |
|---|---|---|---|---|---|---|---|
| Held-out (item 2) | 0.429 | 72.1% | 84.3% | -8.18 | 8.28 | 14 | 43 (38) |
| + items 3-6 (tuned) | 0.269 | 76.1% | 89.6% | -3.02 | 3.67 | 5 | 28 (21) |
| + tail re-read, both halves | 0.254 | 76.8% | 90.4% | -2.62 | 3.38 | 5 | 26 (19) |
| + items 7-9 as kept (app now) | 0.222 | 77.1% | 91.8% | -1.12 | 2.17 | 5 | 22 (15) |

**Still not fixed (reading limits of the 8B reader):** the top of a right-hand column on two-column pages; digits
misread inside a worked sum; a table whose digits are split across lines; an answer made mostly of a sketch; code
from the optional Part 9 filed under 4.1; and the marker crediting work that is not in the text (S10 5.1).

**Trade-off.** The re-reads add calls only where a gap or a short tail is seen (15 half pages on A2: 2 gaps, 13 tails; on A1 the gap rule would read 6 and the tail rule none). They
can file a neighbour's text under the wrong part, so everything they add is flagged for the instructor to check. The
held-out figure (item 2) is the one to quote for unseen scripts. The tuned rows show what the fixes recover on the
scripts they were developed on.

## D15: A long batch survives failures part-way

**What.** A batch of 50 scripts runs for hours, and before this one failure could cost all of it.
1. **One bad script no longer stops the batch.** A script that cannot be opened (damaged PDF) or marked
   (an unexpected error) becomes an incomplete placeholder: every page counts as unread, so it is never
   reported as finished, and it is flagged with the error. The other scripts are marked. Before, the job
   failed, no results were shown, and resuming hit the same script again.
2. **Resume skips finished students.** Each finished student is saved to `partial_results.json` (with the
   rubric and model). A resumed job loads them and goes on from the next student. Before, the file was
   written but never read, so a resume replayed every student through the reply cache (fast, but it
   depended on the cache and re-ran the scorer and re-reads). Saved progress from a different rubric or
   model is ignored rather than mixed in.
3. **Failures in a row stop the batch.** Three scripts failing one after another point to a problem for every
   script (e.g. Ollama stopped), so the batch stops with finished students saved, rather than flagging the
   rest. Failed students are not saved as done, so a resume tries them again.
4. **Retry unread pages** (`review.Run.retry_incomplete`) now opens a script again if it never opened (so a
   replaced file works), and one student failing there no longer stops the others.
5. **Stop is never swallowed.** `JobCancelled` is now a `BaseException`, so the per-student `except Exception`
   cannot catch it.
6. **Bug found on the way:** `retry_incomplete` called `reread_flags` without importing it (D14), so Retry
   unread pages would have crashed on first use. No test covered it; `tests/test_batch_resume.py` now does.

7. **Rubric drafts are checked against a typed paper's own text** (`rubric.paper_outline`, `match_paper`). Found in
   the browser check: on the real A1 paper the draft gave every part 5 marks (115 in all) although each problem
   prints its total (20+20+20+25+15 = 100), and lost 3(d)-(e), which continue on the next page. When the PDF has
   a text layer with "Problem N" headings, missing lettered parts are asked for one at a time from the page they
   are on (and the problem's first page), and each problem's part marks are scaled to its printed total, in half
   marks, with a note. A part recovered alone tends to come back with the whole problem's marks (3(d) at 20), so
   it starts at its siblings' average. Same paper after the fix: 25 parts, 100 marks, 3(d)-(e) recovered from
   page 4 (that run predates the siblings' average; the test covers it). Photos and papers numbered 1.1, 6.2
   (A2) give no outline and are drafted as before.

**Browser check (2026-12-11, built-in browser, real A1 files).** Drafted from the uploaded paper; approved the
draft; chose a saved rubric; uploaded 3 scripts (found as 3 students, 27 pages); started marking; pressed Stop
after student 1 was saved; Resume logged "Resuming: 1 of 3 submission(s) already marked" and began at student 2;
the batch finished complete (3 of 3). In review: a mark change with a reason updated the total and the change
log; the Excel (Marks, Deductions, Answers, Flags, Rubric) and the feedback zip downloaded, with the change in
the Marks sheet; the change was then reverted. Not exercised in the browser: Retry unread pages (no student was
incomplete; covered by a test) and the native file picker (the pane has none; files were set on the page's own
upload fields).

**Why / requirement.** Prototype (spec §20, 10 marks): an app an instructor can run on a whole class. Robustness
(§13): the app must fail visibly per script, not silently or all at once.

**Trade-off.** A placeholder student shows up in the export with no marks; the flag and the incomplete state say
why. The three-in-a-row rule could stop a batch that only had three bad files in a row; it can be resumed
straight away.

## D16: Where marking time goes, and what makes it faster

**Why now.** The instructor judged the held-out time too slow: 10 A2 scripts (137 pages) took 4.5 h on the 32 GB
M1 Pro, 426 model calls at about 38 s each, about 27 min per student. Before changing anything we measure.

1. **Timing log** (`GRADEAI_TIMING_LOG`, `marking/llm.py`). One JSON line per model call: stage (`transcribe`,
   `reread_cut`, `reread_gap`, `reread_tail`, `grade`, `grade_retry`, `grade_group`, `moderate`), image sizes,
   context size, and Ollama's own split into reading the prompt and writing the reply. Counts and seconds only,
   no prompt or reply text, so the log holds no student work and can be committed. `marking/timing.py`
   summarises it per stage. First reading (one A2 page): 4,026 prompt tokens, of which about 2,240 are the
   1271x1800 page image and about 1,300 the list of all 28 question parts; 32 s reading, 22 s writing.
2. **Laptop sleep spoils timings.** The first baseline was run on battery with the lid closed: macOS slept 47
   times and single pages took up to 610 s. That run was thrown away. `marking/speed.py` now waits for mains
   power before each arm and marks an arm invalid if `pmset` logged a sleep while it ran.
3. **Speed options, all off by default** (the app behaves as in D15 unless set):
   - `GRADEAI_GRADE_GROUP=problem`: one call marks all parts of a problem (at most 5), instead of one call per
     part (8 calls instead of 28 per A2 student). A part the reply leaves out, or whose criteria it does not
     all assess, is marked again on its own, so a poor group reply costs time, not marks. `GRADE_PROMPT` text
     is unchanged (checked), so cached per-part replies stay valid.
   - `GRADEAI_STUDENT_WORKERS`: several students at once. Pages of one student stay in order (each page's
     prompt names the question the previous page ended on). Results are put back in folder order; Stop still
     stops; the trained scorer is behind a lock. Needs an Ollama server with parallel slots; the default Ollama
     app here serves one request at a time (`n_seq_max = 1`), which is why D13's "3 parts at once, 9% faster"
     barely helped. The experiment starts its own `ollama serve` on port 11435 with `OLLAMA_NUM_PARALLEL=3`.
   - `GRADEAI_NUM_CTX`: one context size for every call; Ollama reloads a model when the size changes, and
     parallel requests can only share a model that agrees on it.
   - `GRADEAI_MAX_SIDE`: page image size (default 1800 px). Rendered pages are keyed by size.
   - `GRADEAI_QLIST_CHARS`: characters of each question in the page-reading prompt (default 200).
   - A different model (`qwen3-vl:30b-a3b-instruct`, about 3B parameters active per token).
4. **Experiment** (`scripts/speed_bench.py`). Three A2 scripts (16 + 13 + 10 pages, near the class mean of 13.7)
   marked from an empty reply cache per arm, one setting changed per arm, accuracy scored against the A2
   reference marks for those 3 students (`claude_marks.csv`, written blind by Claude in D14). These 3 scripts
   were part of the D14 held-out set; the held-out figure was reported before any tuning, and this experiment
   compares arms with each other, not with that figure. The "group" arm reuses the baseline's page readings so
   only marking is new. Results: `experiments/results/speed_D16/<arm>/` (metrics.json, timing.md, calls.jsonl).
   Run outputs with student work stay in `data/marking/experiment_runs/speed_D16/`.
5. **GPU estimate without sending student work** (`scripts/replay_benchmark.py`,
   `notebooks/06_gpu_speed_replay.ipynb`). The replay rebuilds each logged call from its counts: a generated
   lined page of the same pixel size, filler text up to the same prompt tokens, and a reply forced to the same
   length, and reads Ollama's own timings. Run on the Mac and on a GPU (Colab/Kaggle T4), the ratio per stage of
   GPU replay to Mac replay scales the real Mac stage times. Smoke test on the Mac: prompt tokens within about
   20 of the real calls, and replayed calls 5-15% faster than the real ones, which is why the GPU is compared
   with a Mac replay and not with the real run. The script is standalone (requests + Pillow) so it runs on a
   fresh notebook without installing the project.

**Why / requirement.** Efficiency (spec §20, 10 marks: at least two efficiency strategies with a speed/accuracy
plot) and the prototype (10 marks): an instructor must be able to mark a class in reasonable time.

**Trade-off.** Grouped marking puts several answers in one prompt, which could let one part's answer influence
another's mark; the per-part fallback and the accuracy comparison are there to catch that. Parallel students
use more memory (one context per slot). Smaller images and a shorter question list may cost reading accuracy.
Each is measured before any default changes.

**Results (2026-12-17; full table in `experiments/results/speed_D16/README.md`).** Keep rule, fixed before the
last two arms ran: part MAE <= 0.18 and exact >= 0.80 (baseline 0.152 / 0.821).

| Arm | Minutes | Part MAE | Exact | Kept |
|---|---|---|---|---|
| baseline (with consistency check) | 90.6 | 0.152 | 0.821 | |
| 3 students at once | 67.7 | 0.152 | 0.821 | yes, now the app default |
| one call per problem (marking only) | 41.6 | 0.193 | 0.810 | no |
| one-sentence reasons (marking only) | 19.2 | 0.223 | 0.798 | no (optional) |
| two-to-three-sentence reasons (marking only) | 19.8 | 0.223 | 0.798 | no |
| 1280 px pages (no consistency check) | 71.3 | 0.396 | 0.774 | no |
| 60-character question list (no consistency check) | 86.6 | 0.229 | 0.810 | no |
| 4B page reader (no consistency check) | 83.0 | 0.366 | 0.833 | no |
| 3 students at once + one-sentence reasons | 53.8 | 0.229 | 0.786 | opt-in only |

6. **Default change: three students at once.** Identical marks on all 84 parts and 25% less time (139 -> 104 s
   per page). `scripts/serve.py` now starts a private `ollama serve` on 127.0.0.1:11436 with 3 slots and one
   16k context and stops it on exit; `--workers 1` restores the old path through the Ollama app. Every other
   option stays off: each one lost accuracy, and the 4B reader and the short question list were not even faster
   (the 4B model writes 1.7 times the tokens per page; the short list caused 5 times the cut-page re-reads).
7. **Bug found by the 4B arm.** A reading containing a terminal control character made openpyxl refuse to save
   the workbook, and the batch then lost `results.json`, which was written after the workbook. Now control
   characters are dropped in `export.py` and `results.json` is written first.
8. **Where the time is.** Most of each call is the model writing its reply at ~22 tokens/s (page reading 26 of
   56 s, part marking 21 of 25 s). On this Mac the remaining levers cost accuracy. How much faster a GPU writes is
   what the replay benchmark (item 5) measures, without sending student work anywhere.
9. **Opt-in fast mode.** Parallel students plus one-sentence reasons: 53.8 min (83 s per page, 41% faster than
   before), part MAE 0.229. It fails the keep rule, so it is off; `GRADEAI_SHORT_REASONS=1` turns it on. The 7
   parts it gets wrong by a mark or more are all rated high or medium risk, so they land in the review list.
