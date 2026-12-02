"""Submission PDF -> per-question student answers (spec Module D).

Uses explicit question-number cues first (handling multi-page and out-of-order answers),
and falls back to keyword overlap matching for unlabelled blocks with an uncertainty flag.
"""

from __future__ import annotations

import re
from typing import Any

_ANS_HEADER_RE = re.compile(
    r"^\s*(?:Answer\s+to\s+|Ans\.?\s*|Question\s+|Q\.?\s*)(\d+(?:\([a-zA-Z0-9]+\))?)\s*[:.)\-]?\s*(.*)$",
    re.IGNORECASE,
)


def _norm_qid(q_num: str) -> str:
    return f"Q{q_num.strip()}"


def _best_question_match(text: str, questions: list[dict[str, Any]]) -> tuple[str | None, float]:
    tokens = {w.lower().strip(".,:;!?()[]{}") for w in text.split() if len(w) > 3}
    if not tokens or not questions:
        return None, 0.0
    best_qid, best_score = None, 0.0
    for q in questions:
        q_tokens = {w.lower().strip(".,:;!?()[]{}") for w in str(q["question_text"]).split() if len(w) > 3}
        if not q_tokens:
            continue
        overlap = len(tokens & q_tokens) / max(len(q_tokens), 1)
        if overlap > best_score:
            best_score = overlap
            best_qid = str(q["question_id"])
    return best_qid, best_score


def segment_answers(
    pages: list[dict[str, Any]],
    questions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Segment extracted submission pages into one answer record per question."""
    known_qids = {str(q["question_id"]).upper(): str(q["question_id"]) for q in questions}
    buckets: dict[str, dict[str, Any]] = {
        str(q["question_id"]): {
            "question_id": str(q["question_id"]),
            "answer_text": "",
            "page_numbers": [],
            "bboxes": [],
            "image_paths": [],
            "segmentation_uncertain": False,
        }
        for q in questions
    }

    active_qid: str | None = None
    for page in pages:
        pnum = int(page["page_number"])
        img_path = page.get("image_path")
        for block in page.get("blocks", []):
            block_txt = str(block["text"]).strip()
            if not block_txt:
                continue

            lines = block_txt.splitlines()
            first_m = _ANS_HEADER_RE.match(lines[0].strip())
            if first_m:
                cand_qid = _norm_qid(first_m.group(1)).upper()
                if cand_qid in known_qids:
                    active_qid = known_qids[cand_qid]
                    body = "\n".join([first_m.group(2).strip(), *lines[1:]]).strip()
                    b = buckets[active_qid]
                    b["answer_text"] = f"{b['answer_text']}\n{body}".strip()
                    if pnum not in b["page_numbers"]:
                        b["page_numbers"].append(pnum)
                    b["bboxes"].append({"page": pnum, "bbox": block["bbox"]})
                    if img_path and img_path not in b["image_paths"]:
                        b["image_paths"].append(img_path)
                    continue

            if active_qid is not None:
                b = buckets[active_qid]
                b["answer_text"] = f"{b['answer_text']}\n{block_txt}".strip()
                if pnum not in b["page_numbers"]:
                    b["page_numbers"].append(pnum)
                b["bboxes"].append({"page": pnum, "bbox": block["bbox"]})
                if img_path and img_path not in b["image_paths"]:
                    b["image_paths"].append(img_path)
            else:
                matched_qid, score = _best_question_match(block_txt, questions)
                if matched_qid is not None:
                    b = buckets[matched_qid]
                    b["answer_text"] = f"{b['answer_text']}\n{block_txt}".strip()
                    if pnum not in b["page_numbers"]:
                        b["page_numbers"].append(pnum)
                    b["bboxes"].append({"page": pnum, "bbox": block["bbox"]})
                    if img_path and img_path not in b["image_paths"]:
                        b["image_paths"].append(img_path)
                    if score < 0.25:
                        b["segmentation_uncertain"] = True

    results: list[dict[str, Any]] = []
    for q in questions:
        qid = str(q["question_id"])
        rec = buckets[qid]
        if not rec["answer_text"].strip():
            rec["segmentation_uncertain"] = True
        results.append(
            {
                "question_id": qid,
                "answer_text": rec["answer_text"],
                "page_number": rec["page_numbers"][0] if rec["page_numbers"] else None,
                "page_numbers": rec["page_numbers"],
                "bboxes": rec["bboxes"],
                "image_path": rec["image_paths"][0] if rec["image_paths"] else None,
                "segmentation_uncertain": rec["segmentation_uncertain"],
            }
        )
    return results
