"""OCR wrapper for scanned pages (optional dependencies in requirements-ocr.txt).

Supports PaddleOCR when installed; otherwise returns an explicit unavailable status with
low_confidence=True so scanned pages are routed to human review instead of failing silently.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def run_ocr(image_path: str | Path, lang: str = "en") -> dict[str, Any]:
    """Run OCR on a rendered page image, returning lines, confidences, and mean_confidence."""
    try:
        from paddleocr import PaddleOCR  # type: ignore
    except ImportError:
        return {
            "available": False,
            "lines": [],
            "text": "",
            "mean_confidence": 0.0,
            "low_confidence": True,
            "detail": "PaddleOCR not installed (see requirements-ocr.txt).",
        }

    ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
    raw = ocr.ocr(str(image_path), cls=True)
    lines = []
    confs = []
    texts = []
    for block in raw or []:
        for entry in block or []:
            box, (txt, conf) = entry[0], entry[1]
            lines.append({"bbox": box, "text": str(txt), "confidence": float(conf)})
            confs.append(float(conf))
            texts.append(str(txt))

    mean_conf = sum(confs) / len(confs) if confs else 0.0
    return {
        "available": True,
        "lines": lines,
        "text": "\n".join(texts),
        "mean_confidence": round(mean_conf, 4),
        "low_confidence": mean_conf < 0.65 or len(lines) == 0,
        "detail": "ok",
    }


def word_error_rate(predicted: str, reference: str) -> float:
    """Levenshtein word error rate (WER) for evaluating OCR separately from grading."""
    p = predicted.split()
    r = reference.split()
    if not r:
        return 0.0 if not p else 1.0
    dp = list(range(len(p) + 1))
    for i, rw in enumerate(r, start=1):
        new_dp = [i]
        for j, pw in enumerate(p, start=1):
            cost = 0 if rw == pw else 1
            new_dp.append(min(new_dp[-1] + 1, dp[j] + 1, dp[j - 1] + cost))
        dp = new_dp
    return round(dp[-1] / len(r), 4)
