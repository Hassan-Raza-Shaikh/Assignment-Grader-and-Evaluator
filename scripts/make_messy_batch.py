"""Make a SYNTHETIC "messy folder" batch: the ways real instructors' scans arrive (not real student data).

Same question paper and rubric as make_sample_batch.py, new students, and these real-world problems:
  * scan_section_C.pdf: one PDF holding three students (a whole stack scanned at once);
  * phone_photos/: an iPhone .HEIC photo plus a JPG stored sideways with an EXIF rotation tag;
  * Fatima_Zahra_sideways.pdf: page 2 scanned sideways with no rotation information;
  * Daniyal_out_of_order/: Q3 answered first, Q1 continued on the next page without a label, a blank page;
  * Mariam_Iqbal/: no name or roll written, faint ink and a shadow across the page;
  * loose IMG_30xx.jpg photos in the top folder: two students mixed together;
  * junk: notes.txt, a .docx, .DS_Store and a __MACOSX folder, which must be skipped.

    python scripts/make_messy_batch.py --out data/marking/messy
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import pillow_heif
from PIL import Image, ImageChops, ImageEnhance

sys.path.insert(0, str(Path(__file__).parent))
from make_sample_batch import FONTS, RUBRIC, _page  # noqa: E402  same paper and rubric

FULL_Q1 = ("A stack is LIFO, last in first out. A queue is FIFO, first in first out. "
           "Stack use: undo button. Queue use: printer jobs.")
FULL_Q3 = "To agree on initial sequence numbers and check both sides can send and receive. SYN, SYN-ACK, ACK."

# name, roll, pages: list of pages, each a list of (label, text); expected marks per question.
STACK = [
    ("Hina Malik", "2023-201", [[("1", FULL_Q1), ("2a", "(x - 3)(x + 3)")], [("2b", "3x = 15\nx = 5"), ("3", FULL_Q3)]],
     {"1": 4, "2a": 2, "2b": 2, "3": 4}),
    ("Omar Farooq", "2023-202", [[("1", "Stack is last in first out (LIFO). Queue is first in first out (FIFO)."),
                                  ("2a", "(x + 3)(x + 3)")],
                                 [("2b", "3x = 20 - 5 = 15, x = 5"), ("3", "SYN, SYN-ACK, ACK")]],
     {"1": 2, "2a": 0, "2b": 2, "3": 2}),
    ("Ayesha Noor", "2023-203", [[("1", FULL_Q1), ("2a", "x^2 - 9 = (x-3)(x+3)")],
                                 [("2b", "3x = 25\nx = 25/3"), ("3", FULL_Q3)]],
     {"1": 4, "2a": 2, "2b": 0, "3": 4}),
]
PHONE = ("Usman Tariq", "2023-210", [[("1", FULL_Q1), ("2a", "(x-3)(x+3)")],
                                     [("2b", "3x = 15, x = 5"),
                                      ("3", "So that both sides synchronise their sequence numbers before sending data.")]],
         {"1": 4, "2a": 2, "2b": 2, "3": 2})
SIDEWAYS = ("Fatima Zahra", "2023-211", [[("1", "Stack is FIFO and queue is LIFO. Stack: browser back button. "
                                               "Queue: line at a bank."), ("2a", "(x-3)(x+3)")],
                                         [("2b", "3x = 15\nx = 5"), ("3", FULL_Q3)]],
            {"1": 2, "2a": 2, "2b": 2, "3": 4})
OUT_OF_ORDER = ("Daniyal Shah", "2023-212", [[("3", FULL_Q3), ("1", "A stack is LIFO and a queue is FIFO.")],
                                             [("", "Uses: stack for undo in an editor, queue for print jobs."),
                                              ("2a", "(x - 3)(x + 3)"), ("2b", "x = 5")],
                                             []],  # blank last page
                {"1": 4, "2a": 2, "2b": 1, "3": 4})
NO_NAME = ("Mariam Iqbal", "", [[("1", "stack = LIFO, queue = FIFO"), ("2a", "(x-3)(x+3)")],
                                [("2b", "3x = 15 so x = 5"), ("3", "")]],
           {"1": 2, "2a": 2, "2b": 2, "3": 0})
LOOSE = [
    ("Zara Khan", "2023-220", [[("1", FULL_Q1), ("2a", "(x-3)(x+3)")], [("2b", "3x = 15, x = 5"), ("3", FULL_Q3)]],
     {"1": 4, "2a": 2, "2b": 2, "3": 4}),
    ("Hamza Ali", "2023-221", [[("1", FULL_Q1), ("2a", "(x-9)(x+9)")], [("2b", "3x=15\nx=5"), ("3", FULL_Q3)]],
     {"1": 4, "2a": 0, "2b": 2, "3": 4}),
]


def _pages(student, font, rng, header=True):
    name, roll, pages, _ = student
    out = []
    for i, blocks in enumerate(pages):
        head = f"Name: {name}    Roll No: {roll}" if (i == 0 and header) else ""
        out.append(_page(blocks, head, font, rng))
    return out


def _faint_with_shadow(img: Image.Image) -> Image.Image:
    img = ImageEnhance.Contrast(img).enhance(0.45)
    w, h = img.size
    shade = Image.linear_gradient("L").rotate(90, expand=True).resize((w, h))  # dark on one side
    shade = shade.point(lambda v: 110 + v * 145 // 255)
    return ImageChops.multiply(img, Image.merge("RGB", [shade] * 3))


def main() -> None:
    Image.init()
    pillow_heif.register_heif_opener()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/marking/messy")
    out = Path(ap.parse_args().out)
    scripts = out / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1)
    expected = []

    def record(student):
        name, roll, _, marks = student
        expected.extend({"student": name, "roll": roll, "question": q, "expected_marks": m} for q, m in marks.items())

    # 1. Whole stack in one PDF.
    stack_pages = [p for i, s in enumerate(STACK) for p in _pages(s, FONTS[i % 3], rng)]
    stack_pages[0].save(scripts / "scan_section_C.pdf", save_all=True, append_images=stack_pages[1:])
    for s in STACK:
        record(s)

    # 2. Phone photos: HEIC page 1, JPG page 2 stored sideways with EXIF orientation 6.
    phone = scripts / "phone_photos"
    phone.mkdir(exist_ok=True)
    p1, p2 = _pages(PHONE, FONTS[0], rng)
    p1.save(phone / "IMG_2001.HEIC", quality=85)
    exif = Image.Exif()
    exif[0x0112] = 6  # viewer must rotate 90° clockwise
    p2.rotate(90, expand=True).save(phone / "IMG_2002.jpg", quality=85, exif=exif)
    record(PHONE)

    # 3. A PDF whose second page was scanned sideways, no metadata.
    s1, s2 = _pages(SIDEWAYS, FONTS[1], rng)
    s1.save(scripts / "Fatima_Zahra_sideways.pdf", save_all=True, append_images=[s2.rotate(-90, expand=True)])
    record(SIDEWAYS)

    # 4. Answers out of order, a continuation without a label, a blank page.
    ooo = scripts / "Daniyal_out_of_order"
    ooo.mkdir(exist_ok=True)
    for j, p in enumerate(_pages(OUT_OF_ORDER, FONTS[2], rng), 1):
        p.save(ooo / f"page{j}.jpg", quality=80)
    record(OUT_OF_ORDER)

    # 5. No name, faint ink, shadow.
    nn = scripts / "Mariam_Iqbal"
    nn.mkdir(exist_ok=True)
    for j, p in enumerate(_pages(NO_NAME, FONTS[0], rng, header=False), 1):
        _faint_with_shadow(p).save(nn / f"scan_{j}.jpg", quality=75)
    record(NO_NAME)

    # 6. Two students' photos loose in the top folder.
    k = 3001
    for i, s in enumerate(LOOSE):
        for p in _pages(s, FONTS[(i + 1) % 3], rng):
            p.save(scripts / f"IMG_{k}.jpg", quality=80)
            k += 1
        record(s)

    # 7. Junk that must be skipped.
    (scripts / "notes.txt").write_text("remember to check Q3 carefully\n")
    (scripts / "marks_template.docx").write_bytes(b"PK\x03\x04 not a real docx")
    (scripts / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")
    (scripts / "__MACOSX").mkdir(exist_ok=True)
    (scripts / "__MACOSX" / "._IMG_3001.jpg").write_bytes(b"\x00\x05\x16\x07")

    (out / "rubric_reference.json").write_text(json.dumps(RUBRIC, indent=2), encoding="utf-8")
    with open(out / "expected_marks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["student", "roll", "question", "expected_marks"])
        w.writeheader()
        w.writerows(expected)
    print(f"Synthetic messy batch written to {out}: {len(expected) // 4} students")


if __name__ == "__main__":
    main()
