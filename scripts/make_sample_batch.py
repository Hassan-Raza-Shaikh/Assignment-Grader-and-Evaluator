"""Make a SYNTHETIC handwritten-style batch for demos and pipeline tests (not real student data).

Text is drawn in handwriting fonts on lined paper with a slight tilt and noise, then saved as a mix of
multi-page PDFs and loose phone-photo-style JPGs in nested folders, to exercise folder intake.
`expected_marks.csv` holds the marks a human would give under the rubric, for a rough accuracy check.

    python scripts/make_sample_batch.py --out data/marking/samples
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = ["/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
         "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
         "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf"]

PAPER = [
    ("1", "Explain the difference between a stack and a queue. Give one real-world use of each.", 4),
    ("2a", "Factorise x^2 - 9.", 2),
    ("2b", "Solve 3x + 5 = 20.", 2),
    ("3", "Why does TCP use a three-way handshake? Name the three messages.", 4),
]

RUBRIC = {
    "title": "Sample Quiz (synthetic)", "approved": True, "notes": "Ignore spelling mistakes.",
    "questions": [
        {"id": "1", "text": PAPER[0][1], "max_marks": 4, "model_answer":
            "Stack is LIFO (last in, first out); queue is FIFO (first in, first out). Uses: undo/browser back for stack; "
            "printer jobs/ticket lines for queue.",
         "criteria": [{"id": "C1", "description": "States stack is LIFO and queue is FIFO", "marks": 2},
                      {"id": "C2", "description": "One valid real-world use for each", "marks": 2}]},
        {"id": "2a", "text": PAPER[1][1], "max_marks": 2, "model_answer": "(x - 3)(x + 3)",
         "criteria": [{"id": "C1", "description": "Correct factorisation (x-3)(x+3)", "marks": 2}]},
        {"id": "2b", "text": PAPER[2][1], "max_marks": 2, "model_answer": "3x = 15, x = 5",
         "criteria": [{"id": "C1", "description": "Correct working (3x = 15)", "marks": 1},
                      {"id": "C2", "description": "Correct answer x = 5", "marks": 1}]},
        {"id": "3", "text": PAPER[3][1], "max_marks": 4, "model_answer":
            "To synchronise sequence numbers and confirm both sides can send and receive before data. SYN, SYN-ACK, ACK.",
         "criteria": [{"id": "C1", "description": "Purpose: synchronise sequence numbers / confirm both directions work",
                       "marks": 2},
                      {"id": "C2", "description": "Names SYN, SYN-ACK, ACK", "marks": 2}]},
    ],
}

# (folder, name, roll, format, answers{qid: text}, expected{qid: marks})
STUDENTS = [
    ("sectionA", "Ali Khan", "2023-041", "pdf", {
        "1": "A stack is LIFO - last in first out, like a pile of plates. A queue is FIFO, first in first out. "
             "Stack use: undo in Word. Queue use: printer jobs waiting to print.",
        "2a": "x^2 - 9 = (x - 3)(x + 3)",
        "2b": "3x + 5 = 20\n3x = 15\nx = 5",
        "3": "TCP does a handshake so both client and server agree on starting sequence numbers and know the "
             "other side can send and receive. Messages: SYN, SYN-ACK, ACK."},
     {"1": 4, "2a": 2, "2b": 2, "3": 4}),
    ("sectionA/sara_ahmed", "Sara Ahmed", "2023-077", "jpg", {
        "1": "Stack is FIFO and queue is LIFO. Stack used in browser back button, queue in a bank line.",
        "2a": "(x - 9)(x + 1)",
        "2b": "3x = 20 - 5 = 15\nx = 15/3 = 5",
        "3": "It makes the connection reliable. SYN then ACK."},
     {"1": 2, "2a": 0, "2b": 2, "3": 1}),
    ("sectionB", "Bilal Raza", "2023-102", "pdf", {
        "1": "stack - last in first out. queue - first in first out.",
        "2a": "(x-3)(x+3)",
        "2b": "x = 25/3",
        "3": ""},
     {"1": 2, "2a": 2, "2b": 0, "3": 0}),
    ("sectionB/zain", "Zain Ali", "2023-115", "jpg", {
        "1": "A stack is LIFO - last in first out, like a pile of plates. A queue is FIFO, first in first out. "
             "Stack use: undo in Word. Queue use: printer jobs waiting to print.",
        "2a": "x^2 - 9 = (x - 3)(x + 3)",
        "2b": "3x = 15 so x = 5",
        "3": "Three way handshake = SYN, SYN-ACK, ACK. It is used so both sides synchronise sequence numbers."},
     {"1": 4, "2a": 2, "2b": 2, "3": 4}),
]


def _wrap(draw, text, font, width):
    lines = []
    for para in text.split("\n"):
        words, cur = para.split(" "), ""
        for w in words:
            test = (cur + " " + w).strip()
            if draw.textlength(test, font=font) > width and cur:
                lines.append(cur)
                cur = w
            else:
                cur = test
        lines.append(cur)
    return lines


def _page(blocks: list[tuple[str, str]], header: str, font_path: str, rng: random.Random) -> Image.Image:
    W, H = 1240, 1754
    img = Image.new("RGB", (W, H), (250, 248, 240))
    d = ImageDraw.Draw(img)
    for y in range(160, H - 60, 48):
        d.line([(60, y), (W - 60, y)], fill=(190, 205, 230), width=2)
    d.line([(120, 0), (120, H)], fill=(230, 160, 160), width=2)
    font = ImageFont.truetype(font_path, 34)
    ink = (25, 35, 90)
    d.text((140, 70), header, font=font, fill=ink)
    y = 175
    for label, text in blocks:
        if label:  # empty label = an answer continued from the previous page
            d.text((135, y), f"Q{label})", font=font, fill=ink)
        for line in _wrap(d, text or " ", font, W - 340):
            d.text((260 + rng.randint(-4, 4), y), line, font=font, fill=ink)
            y += 48
        y += 48
    img = img.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, fillcolor=(235, 233, 225))
    return img.filter(ImageFilter.GaussianBlur(0.6))


def main() -> None:
    Image.init()  # load all format plugins; the PDF writer needs the JPEG one registered
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/marking/samples")
    out = Path(ap.parse_args().out)
    rng = random.Random(0)
    (out / "scripts").mkdir(parents=True, exist_ok=True)

    # Typed question paper.
    paper = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(paper)
    f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 32)
    d.text((80, 80), "AI341 Sample Quiz (synthetic) - Total 12 marks", font=f, fill="black")
    y = 180
    for qid, text, marks in PAPER:
        for line in _wrap(d, f"Q{qid}. {text} [{marks} marks]", f, 1080):
            d.text((80, y), line, font=f, fill="black")
            y += 46
        y += 30
    paper.save(out / "question_paper.pdf")
    (out / "rubric_reference.json").write_text(json.dumps(RUBRIC, indent=2), encoding="utf-8")

    rows = []
    for i, (folder, name, roll, fmt, answers, expected) in enumerate(STUDENTS):
        font = FONTS[i % len(FONTS)]
        qids = list(answers)
        pages = [_page([(q, answers[q]) for q in qids[:2]], f"Name: {name}    Roll No: {roll}", font, rng),
                 _page([(q, answers[q]) for q in qids[2:]], "", font, rng)]
        target = out / "scripts" / folder
        target.mkdir(parents=True, exist_ok=True)
        if fmt == "pdf":
            pages[0].save(target / f"{name.replace(' ', '_')}.pdf", save_all=True, append_images=pages[1:])
        else:
            for j, p in enumerate(pages, 1):
                p.save(target / f"IMG_{1000 + j}.jpg", quality=80)
        rows += [{"student": name, "roll": roll, "question": q, "expected_marks": m} for q, m in expected.items()]
    with open(out / "expected_marks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["student", "roll", "question", "expected_marks"])
        w.writeheader()
        w.writerows(rows)
    print(f"Synthetic batch written to {out}")


if __name__ == "__main__":
    main()
