"""Draft a rubric from the question paper (and optional answer key / instructor rubric text).

The VLM only proposes the rubric. The instructor edits and approves it in the app before any
grading runs, which is what makes the later marks defensible.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from gradeai.utils.atomic import write_text_atomic
from gradeai.marking.llm import DEFAULT_MODEL, ask
from gradeai.marking.schemas import Question, Rubric

SYSTEM = (
    "You are an experienced university instructor preparing a marking scheme. "
    "Be precise, use the question labels exactly as printed, and never invent questions."
)

DRAFT_PROMPT = """Read the question paper in the images{key_clause}.

Produce a marking rubric:
- title: the assignment / quiz name printed on the paper (e.g. "AI341 Quiz 2"), or "" if none.
- One entry per part the student answers separately. If a question or problem has lettered or numbered
  sub-parts (a), b), (i), (ii)), make one entry for EACH sub-part, never one entry for the whole problem.
  id: the question number followed by the part label as printed (e.g. "1", "2a", "3(ii)"; problem 4 part c -> "4c").
- text: the full wording of that part, including any values or definitions it needs from the problem's
  introduction, so the part can be marked on its own.
- max_marks: the marks printed for that part. If marks are printed only for the whole problem, divide them
  across its parts by the work each part needs, keep the problem's total, and say so in notes. If no marks
  are printed at all, choose sensible marks and say so in notes.
- criteria: 1 to 4 concrete, checkable criteria per part. Their marks must add up to max_marks.
- model_answer: the expected answer or key points (from the answer key if given, otherwise your own best answer).
- notes: anything the instructor should check, such as marks you divided or chose.
Skip text the student does not answer: learning goals, submission instructions, part headings and
introductions (their values go into the parts' text instead). Skip optional or bonus parts unless marks are
printed for them. If the paper gives a marking table or total marks for a group of questions, follow it.
{extra}"""

TEXT_PROMPT = """Convert this marking scheme into the rubric structure. Keep every question, label, mark and
criterion the instructor wrote; do not add or drop marks. Criteria marks must add up to each question's max_marks.
Put the assignment name (if given) in title, and general instructions that apply to every question (for example
"ignore spelling") in notes. Use the question labels as written, without a leading "Q" (Q2a -> 2a).

Question paper text (may be empty):
{paper}

Instructor's marking scheme:
{scheme}
"""


def _fix_marks(rubric: Rubric) -> Rubric:
    """Make criterion marks add up to the question's max marks (printed marks win)."""
    fixes = []
    for q in rubric.questions:
        total = sum(c.marks for c in q.criteria)
        if q.max_marks <= 0 and total > 0:
            q.max_marks = total
        elif q.criteria and abs(total - q.max_marks) > 1e-6:
            if total > 0:
                for c in q.criteria:
                    c.marks = round(c.marks * q.max_marks / total, 2)
            else:
                share = round(q.max_marks / len(q.criteria), 2)
                for c in q.criteria:
                    c.marks = share
            fixes.append(q.id)
        # Labels as printed but without a "Q"/"Question" prefix (the app adds "Q" itself), and criteria named
        # C1, C2, ... per question: models invent ids like "Q1a" that look like question parts.
        q.id = re.sub(r"^(question|ques|q)\s*\.?\s*(?=\d)", "", q.id.strip(), flags=re.I) or q.id.strip()
        for i, c in enumerate(q.criteria, 1):
            c.id = f"C{i}"
    if fixes:
        rubric.notes = (rubric.notes + f" [Auto-adjusted criterion marks to match max marks for: {', '.join(fixes)}]").strip()
    rubric.approved = False
    return rubric


def draft_rubric(
    paper_pages: list[Path],
    key_pages: list[Path] | None = None,
    instructions: str = "",
    model: str = DEFAULT_MODEL,
    page_texts: list[str] | None = None,
) -> Rubric:
    """Ask the VLM to read the question paper (and answer key) images and propose a rubric.

    `page_texts` is the paper's own text layer, one string per page of `paper_pages` ("" for photos). When
    it shows numbered problems, the draft is checked against it (`match_paper`)."""
    rubric = _draft(paper_pages, key_pages or [], instructions, model)
    outline = paper_outline(page_texts or [])
    if outline:
        rubric = match_paper(rubric, outline, list(paper_pages), instructions, model)
    return _fix_marks(rubric)


def _prompt(key: bool, instructions: str) -> str:
    return DRAFT_PROMPT.format(key_clause=" followed by the answer key / marking guide" if key else "",
                               extra=f"\nInstructor's instructions: {instructions}" if instructions else "")


def _draft(paper_pages: list[Path], key_pages: list[Path], instructions: str, model: str) -> Rubric:
    prompt = _prompt(bool(key_pages), instructions)
    pages = list(paper_pages) + list(key_pages)
    if len(pages) <= 4:
        # One entry per sub-part makes long replies (25 parts on the real AI341 paper, D13), so allow room.
        return ask(prompt, Rubric, model=model, images=pages, system=SYSTEM, max_tokens=14000, num_ctx=32768)
    # Long papers: one page at a time, then merge (small local models handle few images per call).
    # A page dense with sub-parts needs a long reply: at the default 2048 tokens the real AI341 A2 paper lost
    # 6.2, 6.3, 8.1 and 8.2 (D14).
    merged: dict[str, Question] = {}
    found_on: dict[str, int] = {}
    title = ""
    one_page = "\nThis is one page of a longer paper; list only questions visible on it."
    for i, page in enumerate(pages):
        part = ask(prompt + one_page, Rubric, model=model, images=[page], system=SYSTEM, max_tokens=6000,
                   num_ctx=16384)
        title = title or part.title
        for q in part.questions:
            merged.setdefault(q.id, q)
            found_on.setdefault(q.id, i)
    # Numbered items skipped on a dense page (6.2, 6.3 between 6.1 and 6.4; 8.1, 8.2 before 8.3 on the real
    # A2 paper, D14): ask the pages beside the gap for each missing item on its own (a short reply), take only
    # that item, and stop at the first page that has it.
    for item, candidates in _gap_pages(found_on).items():
        for page_index in candidates:
            if item in {_item_number(k) for k in merged}:
                break
            part = ask(prompt + one_page + _gap_request([item]), Rubric, model=model, images=[pages[page_index]],
                       system=SYSTEM, max_tokens=6000, num_ctx=16384)
            for q in part.questions:
                if _item_number(q.id) == item and q.id not in merged:
                    merged[q.id] = q
    order = [k for k in merged if k in found_on]
    for k in [k for k in merged if k not in found_on]:  # gap items go after the nearest lower item
        before = [i for i, o in enumerate(order) if _item_number(o) and (_sort_key(o), o) < (_sort_key(k), k)]
        order.insert(before[-1] + 1 if before else len(order), k)
    return Rubric(title=title, questions=_answerable([merged[k] for k in order]))


# ---------- checking a draft against a typed paper's own text (D15) ----------
# On the real AI341 A1 paper (4 pages) the model gave every part 5 marks although each problem prints its
# total ("(20 marks)"), and lost 3(d)-(e), which continue on the next page. A typed paper's text layer says
# both without a model, so the draft is checked against it.

_HEADING = re.compile(r"^\s*(?:Problem|Question|Q)\.?\s*(\d+)\b", re.I)
_PRINTED_TOTAL = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*marks?\s*\)", re.I)
_PART = re.compile(r"^\s*\(([a-z])\)\s")


def paper_outline(page_texts: list[str]) -> dict[str, dict]:
    """Problem number -> {"total": printed marks or None, "parts": {letter: page index}} from a typed paper's
    text, e.g. {"3": {"total": 20.0, "parts": {"a": 2, ..., "e": 3}}}. Empty when no numbered problem
    headings are found (photos, or a paper laid out some other way): then nothing is checked."""
    out: dict[str, dict] = {}
    current = None
    for page, text in enumerate(page_texts):
        for line in text.splitlines():
            m = _HEADING.match(line)
            if m:
                current = out.setdefault(m.group(1), {"total": None, "parts": {}})
            if current is None:
                continue  # cover page and instructions
            t = _PRINTED_TOTAL.search(line)
            if t and current["total"] is None and not current["parts"]:
                current["total"] = float(t.group(1))
            p = _PART.match(line)
            if p:
                current["parts"].setdefault(p.group(1), page)
    return {k: v for k, v in out.items() if v["parts"] or v["total"]}


def _part_key(qid: str) -> tuple[str, str] | None:
    """'3d' / '3(d)' / 'Q3 d' / '3.d' -> ('3', 'd'); None for ids without a problem number and a letter."""
    m = re.match(r"^\D*?(\d+)\s*[.\-]?\s*\(?([a-z])\)?(?![a-z])", qid.strip(), re.I)
    return (m.group(1), m.group(2).lower()) if m else None


def match_paper(rubric: Rubric, outline: dict[str, dict], pages: list[Path], instructions: str,
                model: str) -> Rubric:
    """Add parts the paper has but the draft lost, and keep each problem's printed total."""
    notes: list[str] = []
    have = {_part_key(q.id): q for q in rubric.questions if _part_key(q.id)}
    questions = list(rubric.questions)
    recovered: set[str] = set()
    for num, info in outline.items():
        for letter, page in info["parts"].items():
            if (num, letter) in have:
                continue
            label = f"{num}({letter})"
            # The page the part is on, and the problem's first page for its definitions.
            first = min(info["parts"].values())
            imgs = [pages[i] for i in dict.fromkeys([first, page]) if i < len(pages)]
            reply = ask(_prompt(False, instructions) + "\nThese pages are from a longer paper." + _gap_request([label]),
                        Rubric, model=model, images=imgs, system=SYSTEM, max_tokens=6000, num_ctx=16384)
            found = next((q for q in reply.questions if _part_key(q.id) == (num, letter)), None)
            if found is None:
                notes.append(f"The paper has {label} (page {page + 1}) but no entry could be drafted for it: add it.")
                continue
            have[(num, letter)] = found
            recovered.add(found.id)
            later = [i for i, q in enumerate(questions)
                     if _part_key(q.id) and (int(_part_key(q.id)[0]), _part_key(q.id)[1]) > (int(num), letter)]
            questions.insert(later[0] if later else len(questions), found)
            notes.append(f"{label} was missed on the first reading and drafted again from page {page + 1}.")
    for num, info in outline.items():
        parts = [q for q in questions if _part_key(q.id) and _part_key(q.id)[0] == num]
        # Asked for on its own, a part cannot see its siblings and tends to get the whole problem's marks
        # (3(d) came back at 20 of 20 on the real A1 paper), so it starts at the average of the others.
        others = [q.max_marks for q in parts if q.id not in recovered and q.max_marks > 0]
        for q in parts:
            if q.id in recovered and others:
                q.max_marks = round(sum(others) / len(others) * 2) / 2
        drafted = round(sum(q.max_marks for q in parts), 2)
        total = info["total"]
        if not total or not parts or drafted <= 0 or abs(drafted - total) < 1e-6:
            continue
        for q in parts:  # keep the model's proportions, in half marks
            q.max_marks = max(0.5, round(q.max_marks * total / drafted * 2) / 2)
        biggest = max(parts, key=lambda q: q.max_marks)
        biggest.max_marks = round(biggest.max_marks + total - sum(q.max_marks for q in parts), 2)
        notes.append(f"Problem {num} prints {total:g} marks; its parts' marks were scaled from {drafted:g} to "
                     f"match. Check how they are divided.")
    note = " ".join(notes)
    return rubric.model_copy(update={"questions": questions,
                                     "notes": (rubric.notes + (" " if rubric.notes else "") + note).strip()})


def _gap_request(wanted: list[str]) -> str:
    """Ask for the missing items only. A dense page's full reply runs out of room before its last items (the
    reply is cut and the partial list kept), so asking for the whole page again loses them again (D14)."""
    return ("\nOnly these items are wanted from this page: " + ", ".join(wanted) + " (they were missed on a "
            "first reading). List only them, if they are on this page, and leave out every other question.")


def _item_number(qid: str) -> str:
    """'6.2' / '6.2(a)' / '7.1a' -> '6.2' / '6.2' / '7.1'; '' for ids that are not dotted item numbers."""
    m = re.match(r"\s*(?:q\s*)?(\d+\.\d+)", qid, re.I)
    return m.group(1) if m else ""


def _sort_key(qid: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", qid)) or (10**6,)


def _gap_pages(found_on: dict[str, int]) -> dict[str, list[int]]:
    """Dotted item number missing from the draft -> page indexes to ask, nearest first.

    An item N.k is missing when N.j for some j > k was found but N.k was not (so a paper that stops at 6.4
    has no gap after it). The pages asked are the one holding the nearest found item before the gap (or the
    page before the next one, for N.1) and the one holding the nearest found item after it."""
    pages_of: dict[str, int] = {}
    for qid, page in found_on.items():
        num = _item_number(qid)
        if num:
            pages_of[num] = min(page, pages_of.get(num, page))
    by_problem: dict[int, set[int]] = {}
    for num in pages_of:
        major, minor = (int(x) for x in num.split("."))
        by_problem.setdefault(major, set()).add(minor)
    asks: dict[str, list[int]] = {}
    for major, minors in sorted(by_problem.items()):
        for k in range(1, max(minors)):
            if k in minors:
                continue
            lower = [m for m in minors if m < k]
            after = pages_of[f"{major}.{min(m for m in minors if m > k)}"]
            before = pages_of[f"{major}.{max(lower)}"] if lower else max(after - 1, 0)
            asks[f"{major}.{k}"] = list(dict.fromkeys([before, after]))
    return asks


def _answerable(questions: list[Question]) -> list[Question]:
    """Drop entries with no marks and no criteria: headings and instructions the model listed as questions."""
    return [q for q in questions if q.max_marks > 0 or any(c.marks > 0 for c in q.criteria)]


def rubric_from_text(scheme: str, paper_text: str = "", model: str = DEFAULT_MODEL) -> Rubric:
    """Structure an instructor-written marking scheme (pasted text) without changing its marks."""
    return _fix_marks(ask(TEXT_PROMPT.format(paper=paper_text, scheme=scheme), Rubric, model=model, system=SYSTEM))


def save_rubric(rubric: Rubric, path: str | Path) -> None:
    write_text_atomic(path, rubric.model_dump_json(indent=2))


def load_rubric(path: str | Path) -> Rubric:
    return Rubric.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


RUBRIC_COLUMNS = ["question", "question_text", "max_marks", "criterion", "criterion_marks",
                  "criterion_description", "model_answer"]


def rubric_to_rows(rubric: Rubric) -> list[dict]:
    """Flatten to one row per criterion, so the instructor can edit it as a table."""
    return [{"question": q.id, "question_text": q.text, "max_marks": q.max_marks, "criterion": c.id,
             "criterion_marks": c.marks, "criterion_description": c.description, "model_answer": q.model_answer}
            for q in rubric.questions for c in q.criteria]


def rows_to_rubric(rows: list[dict], title: str = "", notes: str = "") -> tuple[Rubric, list[str]]:
    """Rebuild a rubric from edited rows. Returns (rubric, problems); problems must be empty to approve."""
    from gradeai.marking.schemas import Criterion

    problems: list[str] = []
    order: list[str] = []
    qs: dict[str, Question] = {}
    for i, r in enumerate(rows, 1):
        qid = str(r.get("question") or "").strip()
        if not qid:
            continue
        def num(key: str) -> float:
            try:
                return float(r.get(key) or 0)
            except (TypeError, ValueError):
                problems.append(f"Row {i}: '{key}' is not a number.")
                return 0.0
        if qid not in qs:
            order.append(qid)
            qs[qid] = Question(id=qid, text=str(r.get("question_text") or ""), max_marks=num("max_marks"),
                               model_answer=str(r.get("model_answer") or ""), criteria=[])
        q = qs[qid]
        q.text = q.text or str(r.get("question_text") or "")
        q.model_answer = q.model_answer or str(r.get("model_answer") or "")
        q.max_marks = q.max_marks or num("max_marks")
        cid = str(r.get("criterion") or "").strip() or f"C{len(q.criteria) + 1}"
        q.criteria.append(Criterion(id=cid, description=str(r.get("criterion_description") or ""),
                                    marks=num("criterion_marks")))
    for q in qs.values():
        total = round(sum(c.marks for c in q.criteria), 2)
        if abs(total - q.max_marks) > 1e-6:
            problems.append(f"Question {q.id}: criteria add up to {total:g} but max marks is {q.max_marks:g}.")
        if not q.text.strip():
            problems.append(f"Question {q.id}: question text is empty.")
        if len({c.id for c in q.criteria}) != len(q.criteria):
            problems.append(f"Question {q.id}: criterion ids repeat.")
    if not qs:
        problems.append("The rubric has no questions.")
    return Rubric(title=title, notes=notes, questions=[qs[k] for k in order]), problems


def rubric_problems(rubric: Rubric) -> list[str]:
    """What must be fixed before a rubric can be approved (same rules as the table editor)."""
    problems: list[str] = []
    if not rubric.questions:
        problems.append("The rubric has no questions.")
    ids = [q.id.strip() for q in rubric.questions]
    for qid in {i for i in ids if ids.count(i) > 1}:
        problems.append(f"Question label {qid!r} is used more than once.")
    for n, q in enumerate(rubric.questions, 1):
        name = f"Question {q.id}" if q.id.strip() else f"Question #{n}"
        if not q.id.strip():
            problems.append(f"{name}: needs a label, e.g. 1 or 2a.")
        if not q.text.strip():
            problems.append(f"{name}: question text is empty.")
        if not q.criteria:
            problems.append(f"{name}: add at least one criterion.")
        total = round(sum(c.marks for c in q.criteria), 2)
        if q.criteria and abs(total - q.max_marks) > 1e-6:
            problems.append(f"{name}: criteria add up to {total:g} but the question is worth {q.max_marks:g}.")
        if q.max_marks <= 0:
            problems.append(f"{name}: marks must be more than 0.")
        cids = [c.id for c in q.criteria]
        if len(set(cids)) != len(cids):
            problems.append(f"{name}: criterion ids repeat.")
        for c in q.criteria:
            if not c.description.strip():
                problems.append(f"{name}, {c.id}: say what earns these marks.")
    return problems
