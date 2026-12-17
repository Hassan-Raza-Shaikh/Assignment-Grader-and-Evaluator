"""Read and grade one student's submission with the local VLM.

Two steps, on purpose:
  1. transcribe: one call per page image -> text per question part (handwriting, maths, diagrams);
  2. grade: one text-only call per question part, against the approved rubric.
Keeping reading and judging apart makes each step easier for a small local model, lets the
instructor see exactly what the model read, and lets the trained scorer check the same text.
Every reply is cached on disk, so a re-run or a crash does not redo finished work.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, TypeVar

from pydantic import BaseModel

from gradeai.marking.ingest import Submission
from gradeai.marking.llm import CUT_NOTE, DEFAULT_MODEL, LLMError, ask
from gradeai.utils.atomic import write_text_atomic
from gradeai.marking.schemas import (
    Criterion,
    CriterionMark,
    Flag,
    GradedQuestion,
    GroupGrade,
    PageAnswer,
    PageTranscription,
    Question,
    SHORT_REASONS,
    QuestionGrade,
    Rubric,
    StudentResult,
)

PROMPT_VERSION = "v4"  # v3: continuation field; v4: strict schema and loop cut-off (D12). Prompt text
# is part of every cache key too, so editing a prompt re-asks the model without bumping this.
T = TypeVar("T", bound=BaseModel)
CACHE_STATS = {"hit": 0, "miss": 0}  # read by run.py so timings from cached re-runs are not mistaken for speed
# Parts marked at once per student. 1 (one at a time) unless measured faster on this machine; needs Ollama to
# serve parallel requests (OLLAMA_NUM_PARALLEL). On the 32 GB M1 Pro, 3 at once was only 9% faster (D13).
GRADE_WORKERS = max(1, int(os.environ.get("GRADEAI_GRADE_WORKERS", "1")))
# Speed options measured in D16; the defaults are the D14 behaviour.
# GRADEAI_GRADE_GROUP=problem marks all parts of one problem in one call instead of one call per part.
GRADE_GROUP = os.environ.get("GRADEAI_GRADE_GROUP", "part")
GROUP_MAX_PARTS = 5  # a longer group needs a reply long enough to loop or be cut
# Characters of each question shown in the page-reading prompt. The list goes into every page's prompt
# (about 1,300 of its 4,000 tokens on A2), so it is a large share of the reading time.
QLIST_CHARS = int(os.environ.get("GRADEAI_QLIST_CHARS", "200"))
# A separate (smaller, faster) model for reading pages; marking keeps the main model. Writing out a page is
# about 25 s of the 8B model's time on the M1 Pro (D16), so a faster reader is the main lever for reading.
READ_MODEL = os.environ.get("GRADEAI_READ_MODEL", "")
# Lock around the trained scorer: students may be marked in parallel threads (run.STUDENT_WORKERS).
_SCORER_LOCK = threading.Lock()

TRANSCRIBE_SYSTEM = (
    "You transcribe students' handwritten exam answers exactly as written. You never correct, "
    "improve or complete the student's work, and you never grade."
)
# Two D12 additions (margin part labels; "use the question's notation") were removed after a fresh run:
# the reader then copied question text in place of answers and cut answers short (part MAE 0.420 -> 0.517
# on the 6 real scripts, D13). This is the prompt those 0.420 readings came from.
TRANSCRIBE_PROMPT = """This image is page {page_no} of one student's answer script.

Questions on this paper (label: question):
{questions}

Transcribe ALL writing on this page; do not skip anything.
- continuation: any writing at the top of the page before the first question label. It usually continues
  the previous page's answer (the previous page ended in question {prev_qid}). Leave empty if the page starts
  with a question label.
- answers: one entry per labelled answer. question_id: the label the student wrote (match it to the list
  above); "unknown" if you cannot tell.
- text: exactly what the student wrote, including mistakes and crossed-out-but-readable working only if
  it is clearly part of the answer. Write maths in plain text (x^2, sqrt(x), a/b, integral(...)).
  Describe any diagram, graph or table as [Diagram: ...] with its labels and values.
- legible: false if any part is unreadable; write [illegible] where words cannot be read.
Put the student's name in student_name and the roll/registration number in roll_number exactly as
written (leave them empty if not on this page). Do not put them in notes."""

GRADE_SYSTEM = (
    "You are a fair, consistent university examiner. You mark strictly against the rubric, give partial "
    "credit where the rubric allows it, and explain every deduction in terms of the student's own words."
)
GRADE_RULES = """The answer was read from handwriting by a machine, so single symbols can be misread: z as 2, a partial
derivative sign as 2 or d, a lost subscript or superscript. Where a symbol looks wrong but the working
around it is consistent with the right symbol, treat it as a reading slip: judge the working by its
meaning and do not deduct for the symbol. Deduct only for mistakes the student made (wrong step, wrong
value, missing part). The expected answer above is correct; never mark the student down for agreeing
with it.

For every criterion give: criterion_id, awarded, reason (what is right, what is missing or wrong, and why
marks were deducted), evidence (a short exact quote from the student's answer, or "" if nothing relevant).
If the answer is blank or irrelevant, award 0 for each criterion and say so.
confidence: "low" if the transcription looks garbled or you are unsure how to apply the rubric."""
GRADE_PROMPT = """Mark this answer.

Question {qid} ({max_marks} marks): {qtext}

Expected answer / key points:
{model_answer}

Rubric criteria (award between 0 and the criterion's marks, in steps of 0.5):
{criteria}
{notes}{examples}
Student's answer (transcribed from handwriting; [illegible] marks unreadable words):
\"\"\"{answer}\"\"\"

""" + GRADE_RULES
# One problem's parts in one call (GRADE_GROUP=problem, D16). Same instructions per part as GRADE_PROMPT.
GROUP_PROMPT = """Mark these {n} answers by one student. They are the parts of one problem. Mark each part only on
its own answer and against its own criteria; do not move credit between parts.
{notes}
{blocks}

Reply with one entry in parts for each part above, in the same order, with question_id set to the part's label.
""" + GRADE_RULES.replace("The answer was read", "Each answer was read")
SHORT_NOTE = {
    "1": "\nKeep each reason to one sentence of at most 30 words, each evidence quote under 15 words, and the "
         "comment to one short sentence.",
    "2": "\nKeep each reason to two or three sentences (at most 60 words), each evidence quote under 15 words, "
         "and the comment to one short sentence.",
}.get(SHORT_REASONS, "")
GROUP_BLOCK = """=== Part {qid} ({max_marks} marks): {qtext}
Expected answer / key points:
{model_answer}
Rubric criteria (award between 0 and the criterion's marks, in steps of 0.5):
{criteria}
{examples}Student's answer to {qid} (transcribed from handwriting; [illegible] marks unreadable words):
\"\"\"{answer}\"\"\"
"""


def norm_label(label: str) -> str:
    """'Q2(a).' / 'Question 2 a)' / '2a' -> '2a'. Students and models write labels many ways."""
    s = label.strip().lower()
    s = re.sub(r"^(question|ques|qn|problem|prob|q)\s*\.?\s*", "", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", "", s)  # keep the dot only inside a dotted item number: '1.2 (a)' -> '1.2a'
    return re.sub(r"[\s()\[\]:;,\-_]", "", s)


_NUM = r"\d+(?:\.\d+)?"  # a problem number: '2', or a dotted item '1.2' (AI341 Assignment 2 numbers parts 1.1, 1.2(a)...)


def _num_key(number: str) -> tuple[int, ...]:
    """'4' -> (4,), '1.2' -> (1, 2): so problem numbers compare in paper order."""
    return tuple(int(x) for x in number.split("."))


def dotted_items(rubric: Rubric) -> frozenset[str]:
    """Dotted item numbers used by the rubric ('1.2', '4.3'), empty for papers numbered 1, 2a, ... Only lines
    that start with one of these count as a new item in `split_labelled`, so a value such as '0.49' or a
    rubric without dotted ids is never cut."""
    return frozenset(n for n in (_problem_and_part(q.id)[0] for q in rubric.questions) if "." in n)


def match_question(label: str, rubric: Rubric, context: str = "") -> str | None:
    """Map a written label to a rubric question id, or None if it matches nothing.

    `context` is the question matched just before (on this or an earlier page). Students write a heading
    "Problem 2" and then bare parts "a)", "b)", and the model sometimes copies the bare part; on the real
    AI341 batch whole answers were dropped this way (D12). A bare part ("b", "ii") is therefore read as a
    part of the context's problem number. A wrong guess still shows up: the answer lands under a visible
    question in Review, where the instructor sees the page next to it."""
    target = norm_label(label)
    if not target:
        return None
    ids = {norm_label(q.id): q.id for q in rubric.questions}
    if target in ids:
        return ids[target]
    point = re.fullmatch(r"\s*(?:q\.?\s*)?(\d+\.\d+)\s+\(?(?:\d{1,2}|[ivx]{1,4})\s*[.)]?\s*", label, re.I)
    if point and point.group(1) in ids:  # '4.2 2.': the second numbered point of 4.2, not item '4.22' (real A2, D14)
        return ids[point.group(1)]
    number, part = _problem_and_part(target)
    if re.fullmatch(r"\d{2,3}[a-z]*", target) and any("." in i for i in ids):
        # '1-3' or a dropped dot ('13') on a paper numbered 1.1, 1.2, ...: accept only one reading
        digits = re.match(r"\d+", target).group(0)
        dotted = {digits[:i] + "." + digits[i:] for i in range(1, len(digits))}
        found = [d for d in dotted if d + target[len(digits):] in ids or d in ids]
        if len(found) == 1:
            number = found[0]
            target = number + target[len(digits):]
            if target in ids:
                return ids[target]
    part = _problem_and_part(target)[1] or part
    if part and number in ids:  # '1.2(a)' when the rubric marks 1.2 as a whole: its sub-parts are criteria
        return ids[number]
    problem = re.match(_NUM, norm_label(context or ""))
    if problem and re.fullmatch(r"[a-z]{1,4}", target):
        return ids.get(problem.group(0) + target) or ids.get(problem.group(0)) if "." in problem.group(0) \
            else ids.get(problem.group(0) + target)
    if problem and part and "." not in number and problem.group(0).split(".")[0] == number and "." in problem.group(0):
        # '6b' while in item 6.1 (a 'Problem 6' heading gave the bare 'b)' its number): a part of 6.1 (real A2, D14)
        return ids.get(problem.group(0) + part) or ids.get(problem.group(0))
    return None


def problem_heading(label: str, rubric: Rubric) -> str:
    """'Problem 2:-' / 'Q2' -> '2' when the rubric has parts 2a, 2b... but no plain '2'; else ''."""
    target = norm_label(label)
    ids = [norm_label(q.id) for q in rubric.questions]
    if re.fullmatch(_NUM, target) and target not in ids and any(i.startswith(target) for i in ids):
        return target
    return ""


_HEADING_LINE = re.compile(r"^\s*(?:problem|prob|question|q)\s*\.?\s*\d+\b.*$", re.I | re.M)
_PART_LINE = re.compile(r"^\s*\(?([a-h]|iv|v|i{1,3})\s*\)", re.I | re.M)
# '1.2', 'Q2.3;', '4.3 (c)', '1.2a' at the start of a line; group 2 is a part letter written with it.
_ITEM_LINE = re.compile(r"^[ \t]*(?:q[ \t]*\.?[ \t]*)?[\[(]?(\d+\.\d+)(?![\d.])[\])]?[ \t]*"
                        r"(?:\(?([a-h])\)|([a-h])(?![a-z]))?", re.I | re.M)


def _item_lines(text: str, items: frozenset[str]) -> dict[int, tuple[str, str, int]]:
    """Line starts that begin a rubric item ('5.1', 'Q4.3(b)', '[1.3]' on its own line, real A2, D14):
    start -> (item number, part letter, length of the number and its brackets). A calculation such as
    '2.1 = ...' is not an item line. The part label ('(a)') stays in the text, so the marker sees it."""
    out = {}
    for m in _ITEM_LINE.finditer(text) if items else ():
        if m.group(1) in items and not re.match(r"\s*[=+*/×^<>]", text[m.end():]):
            end = m.end(1) + (1 if text[m.end(1):m.end(1) + 1] in ("]", ")") else 0)
            out[m.start()] = (m.group(1), (m.group(2) or m.group(3) or "").lower(), end - m.start())
    return out


CONTINUED = "(continued)"  # label for text that carries on the question before it
# A label that is only a list marker ('②', '•', '-'): the student numbered points or table rows inside an answer
# (7.4's rows were labelled ②③④ on a real A2 script and dropped, D14), so the text carries on that answer.
ENUMERATOR = re.compile(r"^\s*[\u2460-\u2473\u2776-\u277f\u2780-\u2793•·*\-–]+\s*$")


def _problem_and_part(qid: str) -> tuple[str, str]:
    m = re.fullmatch(rf"({_NUM})([a-z]*)", norm_label(qid))
    return (m.group(1), m.group(2)) if m else ("", "")


def split_labelled(label: str, text: str, items: frozenset[str] = frozenset()) -> list[tuple[str, str]]:
    """Split one transcribed answer where the text itself starts a new labelled part.

    The model often puts a whole page under one label: the end of 1e, then 'Problem 2:-', 'a) ...',
    'b) ...' all in one text (real AI341 batch, D12). Lines that start with a problem heading or a part
    label ('b)', '(ii)') begin a new piece. A bare part takes its problem number from the nearest heading
    above it in this text, else from the model's own label: label '4a' on 'a) ... b) ...' gives 4a, 4b.
    (Taking it from the previous page instead filed a whole Problem 4 page under 3a, 3b on the real batch.)

    The text before the label's own part line is the start of the page:
    - if a heading for the label's problem comes later (label '3a' on text that ends 2e, then
      'Problem 3: a) ...'), it carries on the previous question: CONTINUED;
    - if only the part line comes later (label '4a' on '<problem 4 setup> a) ...'), it may be a
      continuation or the new problem's setup, which `assign_answer` decides from the context:
      CONTINUED + ' ' + label.

    `items` (from `dotted_items`): for papers numbered 1.1, 1.2, ... a line that starts with one of these
    numbers (and is not a calculation such as '2.1 = ...') also begins a new piece, labelled with it."""
    number, part = _problem_and_part(label)
    lead = _PART_LINE.match(text)
    if part and lead and re.fullmatch(r"[a-h]", lead.group(1).lower()) and lead.group(1).lower() != part:
        # The student's own label wins: '3d' on 'c) ... d) ...' is 3c then 3d (real batch, D12).
        label, part = number + lead.group(1).lower(), lead.group(1).lower()
    item_at = _item_lines(text, items)
    first = min(item_at, default=None)
    if first is not None and not text[:first].strip():
        # The text starts with the student's own item number: it wins over the model's label ('Part 5: ...'
        # on '5.1: 2, 4, 9 ...', or top-of-page text '5.3: MSE is ...' read as a continuation; real A2, D14).
        num, sub, length = item_at.pop(first)
        label, text = num + sub, re.sub(r"^[ \t]*:[ \t]*", "", text[first + length:])
        number, part = _problem_and_part(label)
        item_at = _item_lines(text, items)
    cuts = sorted({m.start() for m in _HEADING_LINE.finditer(text)} | {m.start() for m in _PART_LINE.finditer(text)}
                  | set(item_at))
    cuts = [c for c in cuts if text[:c].strip()]  # a label at the very start belongs to the given label
    if not cuts:
        return [(label, text)]
    current = number  # problem number for bare parts
    pieces = [(label, text[:cuts[0]])]
    for a, b in zip(cuts, cuts[1:] + [len(text)]):
        chunk = text[a:b]
        head = _HEADING_LINE.match(chunk)
        if a in item_at:
            num, sub, length = item_at[a]
            pieces.append((num + sub, chunk[length:]))
            current = num
        elif head:
            pieces.append((head.group(0).strip(), chunk[len(head.group(0)):]))
            current = re.search(r"\d+", head.group(0)).group(0)
        else:
            bare = _PART_LINE.match(chunk).group(1).lower()
            pieces.append((current + bare if current else bare + ")", chunk))
    later = [_problem_and_part(lab) for lab, _ in pieces[1:]]
    if part and (number, "") in later:
        pieces[0] = (CONTINUED, pieces[0][1])
    elif items and not part and number in items and (number, "") in later:
        # label '5.2' on '<end of 5.1> 5.2) ...': the student's own '5.2)' line starts 5.2 (real A2, D14)
        pieces[0] = (CONTINUED, pieces[0][1])
    elif part and (number, part) in later:
        pieces[0] = (f"{CONTINUED} {label}", pieces[0][1])
    return [(lab, t.strip("\n")) for lab, t in pieces if t.strip() or lab != label]


def assign_answer(label: str, text: str, rubric: Rubric, context: str) -> tuple[list[str], str]:
    """(question ids this text belongs to, new context) for one piece of transcribed answer.

    - CONTINUED text goes to the question before it. 'CONTINUED 4a' (text before the '4a' part line) goes
      to the question before it only if that is in problem 4; after 3e, or at the start of a script, it
      is problem 4's setup and goes to 4a.
    - A label that points back to an earlier problem while we are in a later one ('1e' after 2d) is read
      as that part of the current problem: the model added the wrong number to the student's 'e)'.
    - A 'Problem 2' heading takes its first part from the text ('a) ...'). If the text has no part labels
      at all, it goes to every part of that problem (each part's marker finds its own working) and the
      caller flags it. An empty list means the text matched nothing."""
    ids = {q.id for q in rubric.questions}
    if label.startswith(CONTINUED):
        own = label[len(CONTINUED):].strip()
        if context in ids and (not own or _problem_and_part(own)[0] == _problem_and_part(context)[0]):
            return [context], context
        if not own:
            return [], context
        label = own
    qid = match_question(label, rubric, context)
    if qid:
        (q_num, q_part), (c_num, _) = _problem_and_part(qid), _problem_and_part(context)
        if q_num and c_num and _num_key(q_num) < _num_key(c_num):
            qid = match_question(q_part, rubric, c_num) or qid
        return [qid], qid
    heading = problem_heading(label, rubric)
    if heading:
        first = re.match(r"\s*\(?([a-z]{1,4})\s*[).:]", text, re.I)
        qid = match_question(first.group(1), rubric, heading) if first else None
        if qid:
            return [qid], qid
        parts = [q.id for q in rubric.questions if _problem_and_part(q.id)[0] == heading]
        # Paper numbered 6.1, 6.2, ...: text right under 'Problem 6' with no item number is the first item's
        # answer ('Problem 6' then '(a) ... (b) ...' then '6.2', real A2, D14); later items have numbers. An empty
        # heading ('Q5;') still moves the context there, so the bare 'a)' lines after it reach 5.1.
        dotted = sorted((q.id for q in rubric.questions if _problem_and_part(q.id)[0].split(".")[0] == heading
                         and "." in q.id), key=lambda i: _num_key(_problem_and_part(i)[0]))
        if not parts and dotted:
            return ([dotted[0]] if text.strip() else []), dotted[0]
        return (parts if text.strip() else []), heading
    return [], context


def mark_flags(student_id: str, gq: GradedQuestion, q: Question) -> list[Flag]:
    """Flags that depend on the mark itself (recomputed when a part is marked again)."""
    out = []
    if gq.confidence == "low" and gq.answer_text:
        out.append(Flag(student_id=student_id, question_id=q.id, kind="low_confidence",
                        detail="The model was unsure about this mark."))
    if gq.second_opinion is not None and abs(gq.second_opinion - gq.awarded) > max(1.0, 0.3 * q.max_marks):
        out.append(Flag(student_id=student_id, question_id=q.id, kind="model_disagreement",
                        detail=f"Marking model gave {gq.awarded:g}, our trained scorer gave "
                               f"{gq.second_opinion:g} (out of {q.max_marks:g}). Check the answer."))
    return out


def echoes_question(answer: str, question_text: str, threshold: float = 0.9) -> bool:
    """True if the text read for a part is (almost) all question text: the reader copied the question from
    its prompt instead of the student's work. Seen on 6 parts of one real script (D13): those texts were
    100% question, while no real answer on the 6 scripts was more than 69%. Short answers are skipped."""
    a = re.sub(r"[^a-z0-9]+", "", answer.lower())
    b = re.sub(r"[^a-z0-9]+", "", question_text.lower())
    if len(a) < 30 or not b:
        return False
    found = sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return found / len(a) >= threshold


WHOLE_PROBLEM_NOTE = ("[No answer was labelled {qid}. Below is all of the student's Problem {number} working, "
                      "which may include {qid} under another label. Mark only working that answers {qid}; "
                      "if none does, award 0.]\n")


def whole_problem_texts(texts: dict[str, list[str]], rubric: Rubric) -> dict[str, str]:
    """Problem number -> all text found for its parts, in rubric order, each piece once.

    Used for a part with no answer of its own. On the real AI341 batch most 'missing' answers were on the
    page but under a neighbouring label: parts merged into one answer, or margin labels misread ('c)' read
    as '(2)'). Marking the empty part against its whole problem lets the marker find that working; the
    part is flagged so the instructor checks it (D12)."""
    out: dict[str, list[str]] = {}
    for q in rubric.questions:
        number = _problem_and_part(q.id)[0]
        if not number:
            continue
        pieces = out.setdefault(number, [])
        for t in texts.get(q.id, []):
            if t and t not in pieces:  # a heading's text is given to every part; keep it once
                pieces.append(t)
    return {n: "\n".join(p) for n, p in out.items() if p}


def identity_from_notes(notes: str) -> tuple[str, str]:
    """Some models write 'The student's name is X and roll number is Y' into notes instead of the fields."""
    name = re.search(r"name\s*(?:is|:)\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,3})", notes or "")
    # A roll number must contain a digit: "roll number are not present" once produced the roll "are",
    # which then looked like a different student and split one script in two.
    roll = re.search(r"(?:roll|registration|reg\.?)\s*(?:no\.?|number)?\s*(?:is|:)?\s*"
                     r"([A-Za-z0-9/\-]*\d[A-Za-z0-9/\-]*)", notes or "", re.I)
    name_s = name.group(1).strip() if name else ""
    if name_s.split(" ")[0].lower() in {"not", "none", "unknown", "missing", "illegible", "unclear", "absent", "n/a"}:
        name_s = ""
    roll_s = roll.group(1).strip() if roll and len(roll.group(1)) >= 3 else ""
    return name_s, roll_s


def _cache_path(cache_dir: Path, model: str, kind: str, key: str) -> Path:
    safe_model = model.replace(":", "_").replace("/", "_")
    return cache_dir / "llm" / safe_model / kind / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"


def _cached(cache_dir: Path | None, model: str, kind: str, key: str, schema: type[T], fn: Callable[[], T]) -> T:
    if cache_dir is None:
        return fn()
    path = _cache_path(cache_dir, model, kind, key)
    if path.exists():
        try:
            cached = schema.model_validate(json.loads(path.read_text(encoding="utf-8")))
            CACHE_STATS["hit"] += 1
            return cached
        except ValueError:  # unreadable or from an older schema: ask the model again
            path.unlink(missing_ok=True)
    CACHE_STATS["miss"] += 1
    result = fn()
    write_text_atomic(path, result.model_dump_json(indent=2))
    return result


def transcribe_page(page: Path, rubric: Rubric, page_no: int | str, prev_qid: str,
                    model: str = DEFAULT_MODEL, cache_dir: Path | None = None,
                    stage: str = "transcribe") -> PageTranscription:
    """`stage` only labels the call in the timing log (D16). READ_MODEL, if set, reads instead of `model`."""
    model = READ_MODEL or model
    questions = "\n".join(f"{q.id}: {q.text[:QLIST_CHARS]}" for q in rubric.questions)
    prompt = TRANSCRIBE_PROMPT.format(page_no=page_no, questions=questions, prev_qid=prev_qid or "unknown")
    key = f"{PROMPT_VERSION}|{hashlib.sha1(page.read_bytes()).hexdigest()}|{prompt}"
    return _cached(cache_dir, model, "transcribe", key, PageTranscription,
                   lambda: ask(prompt, PageTranscription, model=model, images=[page], system=TRANSCRIBE_SYSTEM,
                               max_tokens=3000, stage=stage))


def split_page(page: Path) -> tuple[Path, Path]:
    """Cut a page image in two at the emptiest row band between 35% and 65% of its height, so the cut
    falls between lines of writing rather than through one. The halves go in a `halves/` folder beside
    the page: the renderer finds a script's pages by globbing its folder, so they must not sit next to it."""
    from PIL import Image  # local: only needed for pages that come back cut short

    folder = page.parent / "halves"
    folder.mkdir(exist_ok=True)
    top_path, bottom_path = folder / f"{page.stem}_top.png", folder / f"{page.stem}_bottom.png"
    if top_path.exists() and bottom_path.exists():
        return top_path, bottom_path
    with Image.open(page) as im:
        gray = im.convert("L")
        w, h = gray.size
        px = gray.load()
        band = max(4, h // 40)  # about one line of writing: prefers a real gap, so a fraction is not split

        def ink(y0: int) -> int:  # dark pixels in the band and one band either side (ruled lines are light)
            return sum(1 for y in range(max(0, y0 - band), min(h, y0 + 2 * band)) for x in range(0, w, 2)
                       if px[x, y] < 110)

        cut = min(range(int(h * 0.35), int(h * 0.65), max(1, band // 4)), key=ink) + band // 2
        im.crop((0, 0, w, cut)).save(top_path)
        im.crop((0, cut, w, h)).save(bottom_path)
    return top_path, bottom_path


def drop_repeated_lines(tr: PageTranscription, min_len: int = 25, keep: int = 2) -> PageTranscription:
    """Remove a long line the model wrote more than `keep` times in one answer, and mark that answer not
    fully legible so it is flagged. Catches loops that vary slightly and so escape the exact-repeat cut
    (one real half page came back as 5,000 characters of the same few lines, D12). A student rarely
    writes the same 25+ character line three times."""
    for ans in tr.answers:
        seen: dict[str, int] = {}
        kept, dropped = [], 0
        for line in ans.text.split("\n"):
            key = " ".join(line.lower().split())
            if len(key) >= min_len:
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > keep:
                    dropped += 1
                    continue
            kept.append(line)
        if dropped:
            ans.text = "\n".join(kept)
            ans.legible = False
    return tr


def read_page(page: Path, rubric: Rubric, page_no: int, prev_qid: str,
              model: str = DEFAULT_MODEL, cache_dir: Path | None = None) -> PageTranscription:
    """Read one page; if the reply was cut short by a repetition loop, read it again as two halves.

    On the real AI341 batch 11 of 59 pages were cut short and everything after the loop was lost (D12).
    A half page needs a reply half as long, so the model reaches the end before it starts repeating.
    If the halves fail, the cut full-page reading is kept (it is already flagged)."""
    tr = drop_repeated_lines(transcribe_page(page, rubric, page_no, prev_qid, model=model, cache_dir=cache_dir))
    if CUT_NOTE not in tr.notes:
        return tr
    try:
        top_path, bottom_path = split_page(page)
        top = transcribe_page(top_path, rubric, f"{page_no} (top half)", prev_qid, model=model, cache_dir=cache_dir,
                              stage="reread_cut")
        prev = prev_qid
        for ans in top.answers:
            for label, text in split_labelled(ans.question_id, ans.text, dotted_items(rubric)):
                prev = assign_answer(label, text, rubric, prev)[1]
        bottom = transcribe_page(bottom_path, rubric, f"{page_no} (bottom half)", prev, model=model,
                                 cache_dir=cache_dir, stage="reread_cut")
    except LLMError:
        return tr
    top, bottom = drop_repeated_lines(top), drop_repeated_lines(bottom)
    if copied_questions(top, rubric):
        # The top half came back as the question list (real A2, D14: 5.1(c)-(e) were lost). The cut full-page
        # reading holds the top of the page; add only the bottom half's lines it does not already have.
        return merge_halves(tr, _new_lines(bottom, tr))
    if copied_questions(bottom, rubric):
        return tr
    return merge_halves(top, bottom)


def copied_questions(tr: PageTranscription, rubric: Rubric) -> bool:
    """Most of this reading's answers are question texts copied from the prompt, not the student's work."""
    texts = [a.text for a in tr.answers if len(a.text.strip()) >= 30]
    copied = sum(any(echoes_question(t, q.text) for q in rubric.questions) for t in texts)
    return copied >= 2 and copied * 2 >= len(texts)


def _new_lines(tr: PageTranscription, seen: PageTranscription) -> PageTranscription:
    """`tr` without the lines that already appear in `seen` (spacing and case ignored)."""
    def key(line: str) -> str:
        return re.sub(r"\s+", "", line.lower())
    have = {key(l) for a in seen.answers for l in a.text.splitlines()} | {key(l) for l in seen.continuation.splitlines()}
    def keep(text: str) -> str:
        return "\n".join(l for l in text.splitlines() if key(l) and key(l) not in have)
    answers = [a.model_copy(update={"text": keep(a.text)}) for a in tr.answers]
    return tr.model_copy(update={"continuation": keep(tr.continuation), "answers": [a for a in answers if a.text]})


def merge_halves(top: PageTranscription, bottom: PageTranscription) -> PageTranscription:
    """One page reading from two half-page readings: the bottom's continuation carries on the top's last
    answer (or the page's own continuation if the top had no labelled answer)."""
    answers = [a.model_copy() for a in top.answers]
    continuation = top.continuation
    if bottom.continuation.strip():
        if answers:
            answers[-1].text = answers[-1].text.rstrip() + "\n" + bottom.continuation.strip()
        else:
            continuation = (continuation.rstrip() + "\n" + bottom.continuation.strip()).strip()
    answers += [a.model_copy() for a in bottom.answers]
    notes = " ".join(n for n in ("Read as two halves because the full-page reply was cut short.",
                                 top.notes, bottom.notes) if n)
    return PageTranscription(student_name=top.student_name or bottom.student_name,
                             roll_number=top.roll_number or bottom.roll_number,
                             continuation=continuation, answers=answers, notes=notes[:300])


def _format_criteria(criteria: list[Criterion]) -> str:
    return "\n".join(f"- {c.id} ({c.marks} marks): {c.description}" for c in criteria)


def _snap(x: float, cap: float) -> float:
    """Clamp to [0, cap] and round to the nearest 0.25 so marks look like an examiner's."""
    return round(min(max(float(x), 0.0), cap) * 4) / 4


def format_corrections(corrections: list[dict], question: Question, limit: int = 4) -> str:
    """The instructor's earlier corrections on this question (other students), as worked examples for the
    marker. Each is {criterion_id, answer, old, new, reason}. Most recent first, at most `limit`.

    Why: on the real batch the marker was stricter than the instructor on some criteria and looser on
    others (D12). An instructor who corrects a few scripts states their standard; showing those corrections
    lets the rest of the class be marked to it. Answers are trimmed so the prompt stays short."""
    if not corrections:
        return ""
    lines = []
    for c in list(reversed(corrections))[:limit]:
        crit = next((x for x in question.criteria if x.id == c["criterion_id"]), None)
        answer = " ".join(str(c.get("answer", "")).split())
        if len(answer) > 400:
            answer = answer[:400] + " ..."
        lines.append(f'- {c["criterion_id"]} ({crit.description if crit else "criterion"}): another student wrote '
                     f'"{answer}". The model gave {c["old"]:g}; the instructor gave {c["new"]:g}. '
                     f'Instructor\'s reason: {c.get("reason") or "none given"}')
    return ("\nThe instructor corrected these marks on this question for other students. Apply the same "
            "standard to this answer; judge this answer on its own working, do not copy marks:\n"
            + "\n".join(lines) + "\n")


def _grade_prompt(question: Question, answer: str, rubric_notes: str = "",
                  corrections: list[dict] | None = None) -> str:
    return GRADE_PROMPT.format(
        qid=question.id, max_marks=question.max_marks, qtext=question.text,
        model_answer=question.model_answer or "(not given; use the criteria)",
        criteria=_format_criteria(question.criteria),
        notes=f"\nInstructor's marking notes: {rubric_notes}\n" if rubric_notes else "",
        examples=format_corrections(corrections or [], question),
        answer=answer or "[NO ANSWER]",
    ) + SHORT_NOTE


def _left_out(question: Question, raw: QuestionGrade) -> list[str]:
    got = {c.criterion_id.strip() for c in raw.criteria}
    return [c.id for c in question.criteria if c.id not in got]


def _finish(question: Question, raw: QuestionGrade, extra: list[CriterionMark] = ()) -> QuestionGrade:
    """Keep exactly one mark per rubric criterion, capped at its marks; a criterion the model skipped gets 0
    and low confidence so the instructor checks it. `extra`: criteria from a retry, used only where the
    first reply had none."""
    by_id = {c.criterion_id.strip(): c for c in raw.criteria}
    for c in extra:
        by_id.setdefault(c.criterion_id.strip(), c)
    fixed = []
    for crit in question.criteria:
        got = by_id.get(crit.id)
        if got is None:
            fixed.append(CriterionMark(criterion_id=crit.id, awarded=0.0,
                                       reason="The model did not assess this criterion; check manually."))
            raw.confidence = "low"
        else:
            got.criterion_id = crit.id
            got.awarded = _snap(got.awarded, crit.marks)
            fixed.append(got)
    raw.criteria = fixed
    raw.question_id = question.id
    return raw


def grade_answer(question: Question, answer: str, rubric_notes: str = "",
                 model: str = DEFAULT_MODEL, cache_dir: Path | None = None,
                 corrections: list[dict] | None = None) -> QuestionGrade:
    prompt = _grade_prompt(question, answer, rubric_notes, corrections)
    key = f"{PROMPT_VERSION}|{prompt}"
    raw = _cached(cache_dir, model, "grade", key, QuestionGrade,
                  lambda: ask(prompt, QuestionGrade, model=model, system=GRADE_SYSTEM, num_ctx=8192,
                               max_tokens=1200, stage="grade"))
    left_out = _left_out(question, raw)
    extra: list[CriterionMark] = []
    if left_out:
        # On the real A2 scripts 11 criteria in 7 answers came back unassessed and were scored 0 (D14), mostly
        # long answers. Ask once more, naming every criterion; take only the ones the first reply left out.
        retry = (prompt + "\n\nYour reply must have one entry in criteria for each of "
                 + ", ".join(c.id for c in question.criteria) + ". Keep each reason to two or three sentences.")
        try:
            again = _cached(cache_dir, model, "grade", f"{PROMPT_VERSION}|{retry}", QuestionGrade,
                            lambda: ask(retry, QuestionGrade, model=model, system=GRADE_SYSTEM, num_ctx=8192,
                                        max_tokens=1600, stage="grade_retry"))
            extra = [c for c in again.criteria if c.criterion_id.strip() in left_out]
        except LLMError:
            pass
    return _finish(question, raw, extra)


def problem_of(qid: str) -> str:
    """The problem a part belongs to: '3' for 3a, 3(b) and 3.2; the whole id if it has no number."""
    m = re.match(r"\d+", norm_label(qid))
    return m.group(0) if m else qid


def grade_group(questions: list[Question], answers: list[str], rubric_notes: str = "",
                model: str = DEFAULT_MODEL, cache_dir: Path | None = None,
                corrections: dict[str, list[dict]] | None = None) -> list[QuestionGrade]:
    """Mark several parts of one problem in one call (GRADE_GROUP=problem, D16).

    Why: per-part marking is about 28 calls per A2 student, each re-reading the same instructions. One call
    per problem cuts that to 8. A part the reply leaves out, or whose criteria it does not all assess, is
    marked again on its own with `grade_answer`, so a short or muddled group reply costs time, not marks."""
    if len(questions) == 1:
        return [grade_answer(questions[0], answers[0], rubric_notes, model=model, cache_dir=cache_dir,
                             corrections=(corrections or {}).get(questions[0].id))]
    blocks = "\n".join(GROUP_BLOCK.format(
        qid=q.id, max_marks=q.max_marks, qtext=q.text,
        model_answer=q.model_answer or "(not given; use the criteria)",
        criteria=_format_criteria(q.criteria),
        examples=format_corrections((corrections or {}).get(q.id, []), q),
        answer=a or "[NO ANSWER]") for q, a in zip(questions, answers))
    prompt = GROUP_PROMPT.format(n=len(questions), blocks=blocks,
                                 notes=f"\nInstructor's marking notes: {rubric_notes}\n" if rubric_notes else "")
    prompt += SHORT_NOTE
    try:
        reply = _cached(cache_dir, model, "grade_group", f"{PROMPT_VERSION}|{prompt}", GroupGrade,
                        lambda: ask(prompt, GroupGrade, model=model, system=GRADE_SYSTEM, num_ctx=16384,
                                    max_tokens=min(900 * len(questions) + 300, 6000), stage="grade_group"))
        by_part = {}
        for part in reply.parts:
            by_part.setdefault(norm_label(part.question_id), part)
    except LLMError:
        by_part = {}
    out = []
    for q, a in zip(questions, answers):
        raw = by_part.get(norm_label(q.id))
        if raw is None or _left_out(q, raw):
            out.append(grade_answer(q, a, rubric_notes, model=model, cache_dir=cache_dir,
                                    corrections=(corrections or {}).get(q.id)))
        else:
            out.append(_finish(q, raw))
    return out


def transcribe_submission(
    sub: Submission, rubric: Rubric, model: str = DEFAULT_MODEL, cache_dir: Path | None = None,
    on_step: Callable[[str], None] | None = None,
) -> tuple[list[PageTranscription | None], list[Flag]]:
    """Read every page in order. A page the model fails on is None (and flagged), so page numbers stay aligned."""
    note = on_step or (lambda _m: None)
    trs: list[PageTranscription | None] = []
    flags: list[Flag] = []
    prev_qid = ""
    for i, page in enumerate(sub.pages, 1):
        note(f"{sub.student_id}: reading page {i}/{len(sub.pages)}")
        try:
            tr = read_page(page, rubric, i, prev_qid, model=model, cache_dir=cache_dir)
        except LLMError as exc:
            flags.append(Flag(student_id=sub.student_id, kind="llm_error", detail=f"Page {i}: {exc}"))
            trs.append(None)
            continue
        trs.append(tr)
        for ans in tr.answers:
            for label, text in split_labelled(ans.question_id, ans.text, dotted_items(rubric)):
                prev_qid = assign_answer(label, text, rubric, prev_qid)[1]
    fill_gaps(sub, trs, rubric, flags, model=model, cache_dir=cache_dir, on_step=note)
    fill_tails(sub, trs, rubric, flags, model=model, cache_dir=cache_dir, on_step=note)
    return trs, flags


def continuation_only(tr: PageTranscription) -> str:
    """The page's continuation without the lines the model also put under a label: some readings repeat the
    first answer there, or the whole page (real A2, D14), which would file every answer twice."""
    return _new_lines(PageTranscription(continuation=tr.continuation), PageTranscription(answers=tr.answers)).continuation.strip()


def item_pieces(trs: list[PageTranscription | None], rubric: Rubric, context: str = ""):
    """(page index, question id, text) for each piece of student text that goes to exactly one part, in page
    order, by the same label rules as marking. Pieces that only echo the question are skipped."""
    for i, tr in enumerate(trs):
        if tr is None:
            continue
        cont = continuation_only(tr)
        pieces = [(CONTINUED, cont)] if cont and context else []
        for label, ans_text in pieces + [(ENUMERATOR.sub(CONTINUED, a.question_id), a.text) for a in tr.answers]:
            for label, text in split_labelled(label, ans_text, dotted_items(rubric)):
                targets, context = assign_answer(label, text, rubric, context)
                if len(targets) == 1 and text.strip() and not echoes_question(text, rubric_text(rubric, targets[0])):
                    yield i, targets[0], text


def item_pages(trs: list[PageTranscription | None], rubric: Rubric) -> dict[str, list[int]]:
    """Question id -> page indexes (0-based) its labelled text was read on."""
    found: dict[str, list[int]] = {}
    for i, qid, _text in item_pieces(trs, rubric):
        found.setdefault(qid, []).append(i)
    return found


_SUB_LABEL = re.compile(r"^[ \t]*(?:q?\d+(?:\.\d+)?[ \t]*)?\(?([a-h])[).:](?![a-z])|\(([a-h])\)", re.I | re.M)


def missing_sub_parts(question: str, answer: str) -> list[str]:
    """The lettered sub-parts the question asks for after the last one the answer labels, e.g. ['c', 'd']
    when the question has (a)-(d) and the answer stops after (b). Empty when the answer labels no
    sub-parts (no evidence either way) or reaches the last one."""
    asked = sorted(set(re.findall(r"\(([a-h])\)", question)))
    labelled = {(a or b).lower() for a, b in _SUB_LABEL.findall(answer)}
    if len(asked) < 2 or not labelled:
        return []
    return [x for x in asked if x > max(labelled)]


def fill_tails(sub: Submission, trs: list[PageTranscription | None], rubric: Rubric, flags: list[Flag],
               model: str = DEFAULT_MODEL, cache_dir: Path | None = None,
               on_step: Callable[[str], None] | None = None) -> None:
    """Re-read a page boundary when a part's answer stops before the question's last lettered sub-part.

    On the real A2 scripts the reader dropped the end of a part where it crossed a page: 8.2(c)-(d) at the
    top of the next page was skipped (the reading began at '8.3'), and 5.2(b)-(c) at the foot of a page
    was never written out (D14). The top half of the next page is read again with the part named as the
    one being continued. (Re-reading the bottom half of the part's own page was tried and dropped: on A2 it
    mostly re-read text already read, in other notation, so it slipped past the duplicate check, and once
    it filed 5.1(e) under 5.2.) Only lines not already
    read anywhere in the script are added, only text that goes to this part is kept (40+ characters, or a
    later sub-part's label: the re-reading often drops the '(c)'), and only when the part is the last one
    on its page (the missing text can then only be at the boundary). Flagged."""
    note = on_step or (lambda _m: None)
    tried: set[tuple[int, int]] = set()
    for q in rubric.questions:
        pieces = list(item_pieces(trs, rubric))
        text = "\n".join(t for _i, qid, t in pieces if qid == q.id)
        missing = missing_sub_parts(q.text, text)
        if not missing:
            continue
        last = max(i for i, qid, _t in pieces if qid == q.id)
        if [qid for i, qid, _t in pieces if i == last][-1] != q.id:
            continue  # another part follows on the same page: the gap is mid-page, not at a boundary
        for page, half in ((last + 1, 0),):
            if page >= len(trs) or trs[page] is None or (page, half) in tried:
                continue
            tried.add((page, half))
            where = "top" if half == 0 else "bottom"
            note(f"{sub.student_id}: re-reading the {where} of page {page + 1} for the end of {q.id}")
            try:
                part = transcribe_page(split_page(sub.pages[page])[half], rubric, f"{page + 1} ({where} half)",
                                       q.id, model=model, cache_dir=cache_dir, stage="reread_tail")
            except LLMError:
                continue
            part = drop_repeated_lines(part)
            if copied_questions(part, rubric):
                continue
            known = PageTranscription(answers=[PageAnswer(question_id="", text=t) for t in
                                               [tr.continuation for tr in trs if tr] +
                                               [a.text for tr in trs if tr for a in tr.answers]])
            part = _new_lines(part, known)
            keep = [t for _i, qid, t in item_pieces([part], rubric, context=q.id) if qid == q.id]
            added = "\n".join(keep).strip()
            if len(added) < 40 and missing_sub_parts(q.text, text + "\n" + added) == missing:
                continue  # nothing new of any length, and nothing that reaches a later sub-part
            if half == 0:
                trs[page] = trs[page].model_copy(update={"continuation": (added + "\n" + trs[page].continuation).strip()})
            else:
                trs[page] = trs[page].model_copy(update={"answers": list(trs[page].answers) +
                                                         [PageAnswer(question_id=q.id, text=added)]})
            flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="unmapped_text",
                              detail=f"Page {page + 1}: the end of {q.id} ({', '.join(f'({x})' for x in missing)}) "
                                     f"was missed on the first reading and found by reading the {where} half of the "
                                     "page again. Check the page."))
            text = text + "\n" + added
            missing = missing_sub_parts(q.text, text)
            if not missing:
                break


def rubric_text(rubric: Rubric, qid: str) -> str:
    return next((q.text for q in rubric.questions if q.id == qid), "")


def fill_gaps(sub: Submission, trs: list[PageTranscription | None], rubric: Rubric, flags: list[Flag],
              model: str = DEFAULT_MODEL, cache_dir: Path | None = None,
              on_step: Callable[[str], None] | None = None) -> None:
    """Re-read the top half of a page when a part between two answered parts was not found.

    The reader sometimes skips writing at the top of a page: on the real A2 scripts '7.2' at the top of a
    page (7.1 on the page before, 7.3 below it) and '(d) p = 3/8' were never read (D14). Half a page is a
    short reply, so the model reads it more carefully. Only parts with an answered part on each side are
    tried, so a student who stopped early costs no extra calls; each page is re-read at most once. Answers
    found this way are put before the page's own answers and flagged for the instructor to check."""
    note = on_step or (lambda _m: None)
    found = item_pages(trs, rubric)
    order = [q.id for q in rubric.questions]
    tried: set[int] = set()
    for k, qid in enumerate(order):
        if qid in found:
            continue
        before = [found[q][-1] for q in order[:k] if q in found]
        after = [found[q][0] for q in order[k + 1:] if q in found]
        if not before or not after or after[0] in tried or trs[after[0]] is None:
            continue
        page = after[0]
        tried.add(page)
        note(f"{sub.student_id}: re-reading the top of page {page + 1} for {qid}")
        prev = next(q for q in reversed(order[:k]) if q in found)
        try:
            top = transcribe_page(split_page(sub.pages[page])[0], rubric, f"{page + 1} (top half)", prev,
                                  model=model, cache_dir=cache_dir, stage="reread_gap")
        except LLMError:
            continue
        top = drop_repeated_lines(top)
        if copied_questions(top, rubric):
            continue
        new = item_pages([top], rubric)
        gained = [q for q in new if q not in found]
        if not gained:
            continue
        keep, context = [], prev
        for ans in top.answers:  # only the text that went to parts not found before
            pieces = split_labelled(ENUMERATOR.sub(CONTINUED, ans.question_id), ans.text, dotted_items(rubric))
            for label, text in pieces:
                targets, context = assign_answer(label, text, rubric, context)
                if len(targets) == 1 and targets[0] in gained:
                    keep.append(PageAnswer(question_id=targets[0], text=text, legible=ans.legible))
        trs[page] = trs[page].model_copy(update={"answers": keep + list(trs[page].answers)})
        for q in gained:
            found[q] = [page]
            flags.append(Flag(student_id=sub.student_id, question_id=q, kind="unmapped_text",
                              detail=f"Page {page + 1}: {q} was missed on the first reading and found by reading "
                                     "the top half of the page again. Check the page."))


def reread_flags(read_flags: list[Flag], student_ids: list[str]) -> list[Flag]:
    """The flags from reading that marking does not raise again: text found by re-reading part of a page
    (fill_gaps, fill_tails). Unread pages (llm_error) are flagged again by grade_transcribed, so they are
    left out here. They are filed under the student the file became; if one file was split into several
    students the page cannot be tied to one of them, so they go to the first with the page number kept."""
    if not student_ids:
        return []
    return [f.model_copy(update={"student_id": student_ids[0]}) for f in read_flags if f.kind != "llm_error"]


def page_identity(tr: PageTranscription | None) -> tuple[str, str]:
    """(name, roll) written on this page, with the notes fallback for models that ignore the fields."""
    if tr is None:
        return "", ""
    note_name, note_roll = identity_from_notes(tr.notes)
    return (tr.student_name.strip() or note_name), clean_roll(tr.roll_number.strip() or note_roll)


_ROLL_PREFIX = re.compile(r"^(?:(?:reg(?:istration)?|roll|student|id)\b\.?\s*)?(?:(?:no|number)\b\.?\s*)?[#:.\-\s]*", re.I)


def clean_roll(roll: str) -> str:
    """'Reg # 2023999' / 'Roll No: 2023999' -> '2023999'. The model copies the label from some pages and
    not others; on the real AI341 batch '2023999' vs 'Reg # 2023999' split one script into two students."""
    roll = roll.strip()
    labelled = re.fullmatch(r"[A-Za-z .#:/\-]*?(\d{5,})\s*", roll)  # 'Key # 2023999': any label words, then the number
    if labelled:
        return labelled.group(1)
    return _ROLL_PREFIX.sub("", roll) or roll


def _roll_digits(roll: str) -> str:
    """The longest run of 5+ digits in a roll number, or '' (D13: 'Key # 2023999' vs '2023999')."""
    runs = re.findall(r"\d{5,}", roll)
    return max(runs, key=len) if runs else ""


def same_student(a: tuple[str, str], b: tuple[str, str]) -> bool | None:
    """True if the roll numbers match or the names are close (one may be misread); False if they can be
    compared and both differ; None if they cannot be compared (e.g. one page has only a name, the other
    only a roll). Only a clear False starts a new student, so a misread name alone never splits a script."""
    (na, ra), (nb, rb) = a, b
    if _roll_digits(ra) and _roll_digits(ra) == _roll_digits(rb):  # same number under different labels
        return True
    ra, rb = (re.sub(r"[^a-z0-9]", "", r.lower()) for r in (ra, rb))
    na, nb = (" ".join(n.lower().split()) for n in (na, nb))
    if ra and rb and ra == rb:
        return True
    if na and nb and difflib.SequenceMatcher(None, na, nb).ratio() >= 0.8:
        return True
    if (ra and rb) or (na and nb):
        return False
    return None


def split_by_identity(sub: Submission, trs: list[PageTranscription | None]
                      ) -> list[tuple[Submission, list[PageTranscription | None]]]:
    """Split a file/folder that holds several students (a scanned stack, a folder of everyone's photos).
    A new student starts on a page whose name/roll clearly differs from the current student's; pages with
    no name stay with the student before them. Returns [(sub, trs)] unchanged when there is one student."""
    pieces: list[tuple[int, list[int], tuple[str, str]]] = []  # (first page no., page indexes, identity)
    cur: list[int] = []
    cur_id = ("", "")
    for i, tr in enumerate(trs):
        ident = page_identity(tr)
        if cur and any(ident) and any(cur_id) and same_student(cur_id, ident) is False:
            pieces.append((cur[0] + 1, cur, cur_id))
            cur, cur_id = [], ("", "")
        cur.append(i)
        cur_id = (cur_id[0] or ident[0], cur_id[1] or ident[1])
    pieces.append((cur[0] + 1, cur, cur_id))
    if len(pieces) == 1:
        return [(sub, trs)]
    out = []
    for first, idx, (name, roll) in pieces:
        last = idx[-1] + 1
        part = Submission(student_id=f"{sub.student_id}_p{first}", files=sub.files,
                          pages=[sub.pages[i] for i in idx],
                          note=f"{sub.student_id} held {len(pieces)} students; this one is pages {first}-{last}"
                               f" ({name or roll or 'no name found'}). Check the split is right.")
        out.append((part, [trs[i] for i in idx]))
    return out


def grade_transcribed(
    sub: Submission,
    trs: list[PageTranscription | None],
    rubric: Rubric,
    model: str = DEFAULT_MODEL,
    cache_dir: Path | None = None,
    scorer=None,
    on_step: Callable[[str], None] | None = None,
    corrections: dict[str, list[dict]] | None = None,
) -> tuple[StudentResult, list[Flag]]:
    """Assemble one student's answers per question from their page transcriptions, grade each, collect flags.
    `corrections`: question id -> the instructor's corrections on other students (`format_corrections`)."""
    flags: list[Flag] = []
    if sub.note:
        flags.append(Flag(student_id=sub.student_id, kind="identity", detail=sub.note))
    note = on_step or (lambda _m: None)
    texts: dict[str, list[str]] = {}
    pages_of: dict[str, list[int]] = {}  # question -> pages its text came from, so Review can show the page
    legible: dict[str, bool] = {}
    name = roll = ""
    last_qid = ""  # question the previous page ended on, for unlabeled text at the top of a page
    context = ""  # last question or 'Problem N' heading seen, for bare part labels like 'b)'
    rubric_text = {q.id: q.text for q in rubric.questions}
    for i, tr in enumerate(trs, 1):
        if tr is None:
            flags.append(Flag(student_id=sub.student_id, kind="llm_error",
                              detail=f"Page {i} could not be read by the model, so this student's marks are "
                                     "INCOMPLETE. Use 'Retry unread pages' in Review."))
            continue
        page_name, page_roll = page_identity(tr)
        name, roll = name or page_name, roll or page_roll
        cont = continuation_only(tr)
        pieces = []  # (model's label, text) in page order; the continuation carries on the previous question
        if cont:
            if last_qid:
                context = last_qid
                pieces.append((CONTINUED, cont))
            else:
                flags.append(Flag(student_id=sub.student_id, kind="unmapped_text",
                                  detail=f"Page {i}: unlabeled text at the top of the first page: {cont[:150]}"))
        pieces += [(ENUMERATOR.sub(CONTINUED, a.question_id), a.text, a.legible) for a in tr.answers]
        echoed: list[str] = []
        unmatched: list[str] = []  # one flag per page: a page of code for an unmarked part is many pieces
        for piece in pieces:
            ans_label, ans_text, ans_legible = piece if len(piece) == 3 else (*piece, True)
            for label, text in split_labelled(ans_label, ans_text, dotted_items(rubric)):
                targets, context = assign_answer(label, text, rubric, context)
                if not targets:
                    if text.strip():
                        unmatched.append(text.strip())
                    continue
                if len(targets) > 1:
                    flags.append(Flag(student_id=sub.student_id, kind="unmapped_text",
                                      detail=f"Page {i}: '{label}' had no part labels, so its text was given to "
                                             f"{', '.join(targets)}; check those marks: {text[:120]}"))
                if len(targets) == 1 and echoes_question(text, rubric_text.get(targets[0], "")):
                    # The reader copied the question from its prompt (seen on pages holding only a printed
                    # plot, D14): keeping it would add question text to an answer that may be real.
                    echoed.append(targets[0])
                    continue
                for qid in targets:
                    texts.setdefault(qid, []).append(text.strip())
                    pages_of.setdefault(qid, []).append(i)
                    legible[qid] = legible.get(qid, True) and ans_legible
                last_qid = targets[-1] if len(targets) == 1 else last_qid
        if unmatched:
            more = f" (and {len(unmatched) - 1} more pieces)" if len(unmatched) > 1 else ""
            flags.append(Flag(student_id=sub.student_id, kind="unmapped_text",
                              detail=f"Page {i}: text not matched to a question{more}: {unmatched[0][:150]}"))
        if echoed:
            flags.append(Flag(student_id=sub.student_id, question_id=echoed[0] if len(echoed) == 1 else "",
                              kind="illegible",
                              detail=f"Page {i}: the text read for {', '.join(echoed[:6])}"
                                     f"{' and others' if len(echoed) > 6 else ''} was the question itself, not the "
                                     "student's work, so it was left out. Check the page."))

    problem_texts = whole_problem_texts(texts, rubric)
    jobs = []  # (question, answer shown to the instructor, text sent to the marker, pages)
    for q in rubric.questions:
        answer = "\n".join(t for t in texts.get(q.id, []) if t)
        to_mark = answer
        pages = sorted(set(pages_of.get(q.id, [])))
        if not answer:
            number = _problem_and_part(q.id)[0]
            if problem_texts.get(number):
                answer = problem_texts[number]
                pages = sorted({pg for qid, ps in pages_of.items() if _problem_and_part(qid)[0] == number for pg in ps})
                to_mark = WHOLE_PROBLEM_NOTE.format(number=number, qid=q.id) + answer
                flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="missing_answer",
                                  detail=f"No answer was labelled {q.id}, so it was marked against all of the "
                                         f"student's Problem {number} text. Check the page and the mark."))
            else:
                flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="missing_answer",
                                  detail="No answer found for this part (blank, or written under another label)."))
        jobs.append((q, answer, to_mark, pages))

    def mark(job) -> QuestionGrade | LLMError:
        q, _, to_mark, _ = job
        note(f"{name or sub.student_id}: marking Q{q.id}")
        try:
            return grade_answer(q, to_mark, rubric.notes, model=model, cache_dir=cache_dir,
                                corrections=(corrections or {}).get(q.id))
        except LLMError as exc:
            return exc

    def mark_group(group: list) -> list[QuestionGrade | LLMError]:
        for q, *_ in group:
            note(f"{name or sub.student_id}: marking Q{q.id}")
        try:
            return grade_group([j[0] for j in group], [j[2] for j in group], rubric.notes, model=model,
                               cache_dir=cache_dir, corrections=corrections)
        except LLMError as exc:
            return [exc] * len(group)

    # Parts are independent, so they can be marked at the same time when Ollama serves parallel requests
    # (GRADE_WORKERS). Results are collected in rubric order, so output does not depend on the setting.
    if GRADE_GROUP == "problem":
        groups: list[list] = []
        for job in jobs:
            if groups and problem_of(groups[-1][-1][0].id) == problem_of(job[0].id) \
                    and len(groups[-1]) < GROUP_MAX_PARTS:
                groups[-1].append(job)
            else:
                groups.append([job])
        if GRADE_WORKERS > 1:
            with ThreadPoolExecutor(GRADE_WORKERS) as pool:
                marks = [m for ms in pool.map(mark_group, groups) for m in ms]
        else:
            marks = [m for g in groups for m in mark_group(g)]
    elif GRADE_WORKERS > 1:
        with ThreadPoolExecutor(GRADE_WORKERS) as pool:
            marks = list(pool.map(mark, jobs))
    else:
        marks = [mark(job) for job in jobs]

    graded: list[GradedQuestion] = []
    for (q, answer, _, pages), g in zip(jobs, marks):
        if isinstance(g, LLMError):
            flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="llm_error", detail=str(g)))
            g = QuestionGrade(question_id=q.id, confidence="low", criteria=[
                CriterionMark(criterion_id=c.id, awarded=0.0, reason="Not marked: model error.") for c in q.criteria])
        gq = GradedQuestion(
            question_id=q.id, max_marks=q.max_marks, awarded=round(sum(c.awarded for c in g.criteria), 2),
            answer_text=answer, criteria=g.criteria, comment=g.comment, confidence=g.confidence,
            legible=legible.get(q.id, True), pages=pages,
        )
        if not gq.legible:
            flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="illegible",
                              detail="Parts of this answer could not be read; check the page."))
        if echoes_question(answer, q.text):
            flags.append(Flag(student_id=sub.student_id, question_id=q.id, kind="illegible",
                              detail="The text read for this part is the question itself, not the student's "
                                     "work: the page was probably misread. Check the page and the mark."))
        if scorer is not None and answer:
            with _SCORER_LOCK:
                gq.second_opinion = scorer.score_question(q, answer)
        flags.extend(mark_flags(sub.student_id, gq, q))
        graded.append(gq)

    if not name and not roll:
        flags.append(Flag(student_id=sub.student_id, kind="identity",
                          detail="No name or roll number found on the pages; identified by file/folder name only."))
    result = StudentResult(
        student_id=sub.student_id, student_name=name, roll_number=roll,
        source_files=[str(f) for f in sub.files], pages=len(sub.pages),
        page_images=[str(p) for p in sub.pages], questions=graded, model=model,
        unread_pages=[i for i, tr in enumerate(trs, 1) if tr is None],
    )
    return result, flags


def grade_submission(
    sub: Submission,
    rubric: Rubric,
    model: str = DEFAULT_MODEL,
    cache_dir: Path | None = None,
    scorer=None,
    on_step: Callable[[str], None] | None = None,
) -> tuple[StudentResult, list[Flag]]:
    """Read and grade one submission as a single student (no splitting)."""
    trs, read_flags = transcribe_submission(sub, rubric, model, cache_dir, on_step)  # unread pages are flagged below
    res, flags = grade_transcribed(sub, trs, rubric, model, cache_dir, scorer, on_step)
    return res, flags + reread_flags(read_flags, [res.student_id])
