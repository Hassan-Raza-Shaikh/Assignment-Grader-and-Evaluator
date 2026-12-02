"""Assignment PDF -> structured questions (spec Module A).

Rule-based regex extraction for patterns like 'Q1', 'Question 2', '1(a)', '[5 marks]'.
"""

from __future__ import annotations

import re
from typing import Any

_Q_HEADER_RE = re.compile(
    r"^\s*(?:Question\s+|Q\.?\s*)?(\d+(?:\([a-zA-Z0-9]+\))?)\s*[:.)\-]\s*(.+)$",
    re.IGNORECASE,
)
_MARKS_RE = re.compile(
    r"[\[(]\s*(\d+(?:\.\d+)?)\s*(?:marks?|pts?|points?)\s*[\])]",
    re.IGNORECASE,
)


def _infer_question_type(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("draw", "diagram", "sketch", "label the", "flowchart", "topology")):
        return "diagram"
    if any(k in low for k in ("implement", "python", "function", "code", "algorithm", "write a program")):
        return "code"
    if any(k in low for k in ("derive", "solve", "calculate", "compute", "integral", "gradient", "equation")):
        return "math"
    return "theory"


def parse_questions(pages: list[dict[str, Any]], default_marks: float = 5.0) -> list[dict[str, Any]]:
    """Extract question_id, question_text, max_marks, question_type, and evidence location."""
    questions: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for page in pages:
        pnum = int(page["page_number"])
        for block in page.get("blocks", []):
            for line in str(block["text"]).splitlines():
                line_s = line.strip()
                if not line_s:
                    continue
                m = _Q_HEADER_RE.match(line_s)
                if m:
                    if current is not None:
                        questions.append(current)
                    q_num, rest = m.group(1), m.group(2).strip()
                    marks_m = _MARKS_RE.search(rest)
                    max_m = float(marks_m.group(1)) if marks_m else float(default_marks)
                    clean_rest = _MARKS_RE.sub("", rest).strip()
                    current = {
                        "question_id": f"Q{q_num}",
                        "question_number": q_num,
                        "question_text": clean_rest,
                        "max_marks": max_m,
                        "question_type": _infer_question_type(clean_rest),
                        "page_number": pnum,
                        "bbox": block["bbox"],
                    }
                elif current is not None:
                    # Append continuation text and update marks if specified on a later line.
                    marks_m = _MARKS_RE.search(line_s)
                    if marks_m:
                        current["max_marks"] = float(marks_m.group(1))
                        line_s = _MARKS_RE.sub("", line_s).strip()
                    if line_s:
                        current["question_text"] = f"{current['question_text']} {line_s}".strip()
                        current["question_type"] = _infer_question_type(current["question_text"])

    if current is not None:
        questions.append(current)
    return questions
