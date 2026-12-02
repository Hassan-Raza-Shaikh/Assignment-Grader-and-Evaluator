"""PDF extraction with PyMuPDF (and pure-Python pypdf fallback if native DLLs are blocked).

extract(pdf_path) -> list of pages, each with: page_number, embedded text blocks with bounding boxes,
whether the page looks scanned (little or no text layer), and a rendered PNG path.
Never discards page images: they serve as visual evidence (spec §7.3).
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from gradeai.utils.paths import DATA_DIR


def _render_fallback_page_png(text: str, out_path: Path, page_num: int) -> None:
    """Render extracted text onto a PNG when PyMuPDF rasterization is unavailable."""
    img = Image.new("RGB", (595, 842), color=(252, 252, 252))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((24, 18), f"Page {page_num} (pypdf fallback preview)", fill=(90, 105, 125), font=font)
    y = 44
    for para in text.splitlines():
        for line in textwrap.wrap(para, width=85) or [""]:
            if y > 810:
                break
            draw.text((24, y), line, fill=(20, 28, 38), font=font)
            y += 14
    img.save(out_path)


def _extract_with_pypdf(src: Path, img_dir: Path, min_text_chars: int) -> list[dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(str(src))
    pages: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = (page.extract_text() or "").strip()
        width = float(page.mediabox.width)
        height = float(page.mediabox.height)
        img_path = img_dir / f"page_{idx:03d}.png"
        _render_fallback_page_png(raw_text, img_path, idx)

        blocks = []
        y_cursor = 40.0
        for bno, para in enumerate(p.strip() for p in raw_text.splitlines() if p.strip()):
            blocks.append(
                {
                    "block_no": bno,
                    "bbox": [36.0, round(y_cursor, 2), round(width - 36.0, 2), round(y_cursor + 16.0, 2)],
                    "text": para,
                }
            )
            y_cursor += 20.0

        pages.append(
            {
                "page_number": idx,
                "width": width,
                "height": height,
                "text": raw_text,
                "blocks": blocks,
                "has_images": len(getattr(page, "images", [])) > 0,
                "is_scanned": len(raw_text) < min_text_chars,
                "image_path": str(img_path),
            }
        )
    return pages


def extract(
    pdf_path: str | Path,
    out_dir: str | Path | None = None,
    dpi: int = 150,
    min_text_chars: int = 30,
) -> list[dict[str, Any]]:
    """Extract text blocks, bounding boxes, and rendered PNGs from every page of `pdf_path`."""
    src = Path(pdf_path)
    img_dir = Path(out_dir) if out_dir is not None else (DATA_DIR / "interim" / "pages" / src.stem)
    img_dir.mkdir(parents=True, exist_ok=True)

    try:
        import pymupdf
    except (ImportError, OSError, ModuleNotFoundError):
        return _extract_with_pypdf(src, img_dir, min_text_chars)

    pages: list[dict[str, Any]] = []
    with pymupdf.open(src) as doc:
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi)
            img_path = img_dir / f"page_{idx:03d}.png"
            pix.save(str(img_path))

            raw_blocks = page.get_text("blocks")
            blocks = []
            for b in raw_blocks:
                x0, y0, x1, y1, txt, bno, btype = b[:7]
                cleaned = str(txt).strip()
                if btype == 0 and cleaned:
                    blocks.append(
                        {
                            "block_no": int(bno),
                            "bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)],
                            "text": cleaned,
                        }
                    )

            full_text = "\n".join(b["text"] for b in blocks)
            pages.append(
                {
                    "page_number": idx,
                    "width": float(page.rect.width),
                    "height": float(page.rect.height),
                    "text": full_text,
                    "blocks": blocks,
                    "has_images": len(page.get_images(full=False)) > 0,
                    "is_scanned": len(full_text.strip()) < min_text_chars,
                    "image_path": str(img_path),
                }
            )
    return pages
