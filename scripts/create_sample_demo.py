"""Create clearly labelled synthetic assignment & submission PDFs in sample_data/ for demos/tests."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from gradeai.grading.rubric_generator import draft_rubric
from gradeai.utils.paths import ROOT


def _write_pdf(path: Path, title: str, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=20 * mm, bottomMargin=20 * mm)
    story = [Paragraph(f"<b>{title}</b>", styles["Title"]), Spacer(1, 8)]
    for ln in lines:
        story.append(Paragraph(ln, styles["Normal"]))
        story.append(Spacer(1, 6))
    doc.build(story)


def main() -> None:
    sdir = ROOT / "sample_data"
    sdir.mkdir(parents=True, exist_ok=True)

    _write_pdf(
        sdir / "synthetic_assignment.pdf",
        "SYNTHETIC DEMO ASSIGNMENT — AI341 Sample",
        [
            "Q1: Explain the key difference between a stack and a queue data structure. [4 marks]",
            "Q2: Solve and simplify the algebraic expression x^2 - 1 into factored form. [4 marks]",
            "Q3: Explain why TCP uses a three-way handshake before sending data. [4 marks]",
        ],
    )

    _write_pdf(
        sdir / "synthetic_submission_s001.pdf",
        "SYNTHETIC STUDENT SUBMISSION — Student S001",
        [
            "Q1: A stack follows Last-In First-Out (LIFO) ordering where elements are pushed and popped from the top, whereas a queue follows First-In First-Out (FIFO) ordering with enqueue at the rear and dequeue at the front.",
            "Q2: (x - 1)(x + 1)",
            "Q3: TCP uses SYN, SYN-ACK, and ACK packets so both client and server synchronize initial sequence numbers and confirm bidirectional reachability.",
        ],
    )

    _write_pdf(
        sdir / "synthetic_submission_s002.pdf",
        "SYNTHETIC STUDENT SUBMISSION — Student S002",
        [
            "Q1: A stack is a list of numbers stored in memory.",
            "Q2: x^2 + 1",
            "Q3: TCP sends packets faster than UDP without acknowledgements.",
        ],
    )

    (sdir / "synthetic_roster.csv").write_text(
        "filename,student_identifier\nsynthetic_submission_s001.pdf,S001\nsynthetic_submission_s002.pdf,S002\n",
        encoding="utf-8",
    )

    sample_questions = [
        {
            "question_id": "Q1",
            "question_text": "Explain the key difference between a stack and a queue data structure.",
            "question_type": "theory",
            "max_marks": 4.0,
            "reference_answer": "A stack uses LIFO (Last-In First-Out) while a queue uses FIFO (First-In First-Out).",
        },
        {
            "question_id": "Q2",
            "question_text": "Solve and simplify the algebraic expression x^2 - 1 into factored form.",
            "question_type": "math",
            "max_marks": 4.0,
            "reference_answer": "(x - 1)(x + 1)",
            "criteria": [
                {
                    "criterion_id": "C1",
                    "description": "Correct factored algebraic expression equivalent to x^2 - 1.",
                    "max_marks": 4.0,
                    "verifier": {"kind": "sympy_equivalence", "expected": "x^2 - 1"},
                }
            ],
        },
        {
            "question_id": "Q3",
            "question_text": "Explain why TCP uses a three-way handshake before sending data.",
            "question_type": "theory",
            "max_marks": 4.0,
            "reference_answer": "To establish connection state, synchronize initial sequence numbers, and confirm two-way reachability.",
        },
    ]
    rubric = draft_rubric("SYNTHETIC_DEMO_A1", sample_questions)
    (sdir / "synthetic_rubric.json").write_text(json.dumps(rubric, indent=2), encoding="utf-8")
    print("Created synthetic sample files in:", sdir)


if __name__ == "__main__":
    main()
