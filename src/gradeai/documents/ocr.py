"""OCR for scanned pages. PaddleOCR for printed text, TrOCR for handwriting lines (optional deps).

Return text with per-line confidence and boxes. Low confidence -> review flag downstream.
OCR quality is evaluated separately from grading (CER/WER on a small labelled set).

TODO (Phase 6).
"""
