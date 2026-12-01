"""PDF extraction with PyMuPDF.

extract(pdf_path) -> list of pages, each with: page_number, embedded text blocks with bounding boxes,
whether the page looks scanned (little or no text layer), and a rendered PNG path.
Never discard the page images: they are evidence (spec §7.3).

TODO (Phase 6).
"""
