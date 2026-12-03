"""Document ingestion pipeline: PDF extraction, OCR, question parsing, and answer segmentation."""

from gradeai.documents.assignment_parser import parse_questions
from gradeai.documents.ocr import run_ocr, word_error_rate
from gradeai.documents.pdf_extract import extract
from gradeai.documents.segmentation import segment_answers

__all__ = [
    "extract",
    "parse_questions",
    "run_ocr",
    "segment_answers",
    "word_error_rate",
]
