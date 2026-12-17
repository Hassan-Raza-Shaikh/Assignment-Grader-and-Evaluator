"""Find submissions anywhere under a folder and turn every page into an image.

Grouping rule (works for flat folders and messy nested ones):
  * every PDF is one student's submission (named after the file);
  * all loose images inside one folder are the pages of one student (named after the folder),
    ordered by filename.
A file or folder can still hold several students (a whole stack scanned into one PDF, or everyone's
phone photos dropped in one folder). That is fixed after reading, by `grader.split_by_identity`,
which starts a new student wherever a page shows a different name or roll number.
Files that are not PDFs or images are listed by `skipped_files` so the instructor can see them.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pillow_heif
import pymupdf
from PIL import Image, ImageFilter, ImageOps

pillow_heif.register_heif_opener()  # iPhone photos are .HEIC by default

PDF_EXT = {".pdf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".heic", ".heif"}
SKIP_PARTS = {"__MACOSX", ".git"}
# px; enough for handwriting, small enough for a local VLM. The model reads about one token per 32x32 pixels,
# so 1800 px pages cost about 2,200 image tokens each; GRADEAI_MAX_SIDE tries smaller pages (D16).
MAX_SIDE = int(os.environ.get("GRADEAI_MAX_SIDE", "1800"))
PDF_DPI = 170


@dataclass
class Submission:
    student_id: str
    files: list[Path]
    pages: list[Path] = field(default_factory=list)  # rendered PNGs, filled by render_submission
    note: str = ""  # e.g. why this submission was split out of a shared file


def _natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def _visible(p: Path, root: Path) -> bool:
    rel = p.relative_to(root).parts
    return not any(part.startswith(".") or part in SKIP_PARTS for part in rel)


def find_submissions(root: str | Path) -> list[Submission]:
    """Scan `root` recursively and group files into one Submission per student."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Not a folder: {root}")
    files = [p for p in root.rglob("*") if p.is_file() and _visible(p, root)
             and p.suffix.lower() in PDF_EXT | IMAGE_EXT]

    subs: list[Submission] = []
    for pdf in sorted((p for p in files if p.suffix.lower() in PDF_EXT), key=_natural_key):
        subs.append(Submission(student_id=pdf.stem, files=[pdf]))
    by_folder: dict[Path, list[Path]] = {}
    for img in (p for p in files if p.suffix.lower() in IMAGE_EXT):
        by_folder.setdefault(img.parent, []).append(img)
    for folder, imgs in sorted(by_folder.items()):
        name = folder.name if folder != root else "loose_photos"
        subs.append(Submission(student_id=name, files=sorted(imgs, key=_natural_key)))

    # Make ids unique (two folders can share a name in different branches).
    seen: dict[str, int] = {}
    for s in subs:
        base = s.student_id.strip() or "student"
        seen[base] = seen.get(base, 0) + 1
        s.student_id = base if seen[base] == 1 else f"{base}_{seen[base]}"
    return subs


NOT_A_SCRIPT = re.compile(r"question|paper|rubric|answer[\s_-]*key|\bkey\b|solution|marking|scheme|template",
                          re.I)


def looks_like_paper_or_key(sub: Submission) -> bool:
    """Name suggests a question paper, key or rubric dropped into the scripts folder by mistake."""
    return any(NOT_A_SCRIPT.search(f.stem.replace("_", " ")) for f in sub.files) or bool(
        NOT_A_SCRIPT.search(sub.student_id.replace("_", " ")))


def skipped_files(root: str | Path) -> list[Path]:
    """Visible files under root that will not be read (e.g. .docx, .txt), to show the instructor."""
    root = Path(root).expanduser().resolve()
    return sorted(p for p in root.rglob("*") if p.is_file() and _visible(p, root)
                  and p.suffix.lower() not in PDF_EXT | IMAGE_EXT)


def _fit(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    scale = MAX_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return img


def _left_margin_score(img: Image.Image) -> float:
    """How left-aligned the lines of writing are: (spread of line starts - spread of line ends) / width.
    Negative when lines start at a straight left margin and end raggedly, as upright writing does."""
    g = img.convert("L")
    g.thumbnail((900, 900))
    a = np.asarray(g, dtype=float)
    ink = a < np.asarray(g.filter(ImageFilter.BoxBlur(20)), dtype=float) - 30  # dark against its surroundings
    h, w = ink.shape
    ink = ink[int(h * .03):int(h * .97), int(w * .03):int(w * .97)]
    rows = ink.sum(1)
    threshold = 0.15 * np.percentile(rows, 80)
    starts, ends, band = [], [], []
    for y, v in enumerate(list(rows) + [0]):
        if v > threshold:
            band.append(y)
            continue
        if len(band) >= 4:
            cols = np.nonzero(ink[band[0]:band[-1] + 1].sum(0) > 1)[0]
            if len(cols) > 10:
                starts.append(cols[0])
                ends.append(cols[-1])
        band = []
    if len(starts) < 4:
        return 0.0
    return float((np.std(starts) - np.std(ends)) / ink.shape[1])


def upright(images: list[Image.Image]) -> list[Image.Image]:
    """Turn sideways scans upright. One real A2 script was scanned with every page turned 90 degrees and the
    reader lost whole parts on it (D14). Only landscape pages are considered (handwritten pages are portrait;
    portrait pages are never turned), and one direction is chosen for all of a file's landscape pages, by
    which quarter turn gives the straighter left margin, since one scan shares one orientation."""
    wide = [i for i, im in enumerate(images) if im.width > 1.15 * im.height]
    if not wide:
        return images
    # rotate(90) turns counter-clockwise; rotate(270) is the opposite turn and scores the mirror image
    score = sum(_left_margin_score(images[i].rotate(90, expand=True)) for i in wide) / len(wide)
    if abs(score) < 0.05:
        return images  # no clear margin either way: leave the pages as they are
    angle = 90 if score < 0 else 270
    return [im.rotate(angle, expand=True) if i in wide else im for i, im in enumerate(images)]


def render_file(path: Path, out_dir: Path) -> list[Path]:
    """Render one PDF or image into PNG page images inside out_dir (cached by file content)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    if MAX_SIDE != 1800:
        digest += f"_{MAX_SIDE}px"  # a different page size must not reuse pages rendered at the default
    if path.suffix.lower() in PDF_EXT:
        # '_u' marks renders that went through `upright`; older renders are left alone and not reused
        existing = sorted(out_dir.glob(f"{digest}_u_p*.png"))
        if existing:
            return existing
        with pymupdf.open(path) as doc:
            images = []
            for page in doc:
                pix = page.get_pixmap(dpi=PDF_DPI)
                images.append(_fit(Image.frombytes("RGB", (pix.width, pix.height), pix.samples)))
        pages = []
        for i, img in enumerate(upright(images)):
            out = out_dir / f"{digest}_u_p{i + 1:03d}.png"
            img.save(out)
            pages.append(out)
        return pages
    out = out_dir / f"{digest}_u.png"
    if not out.exists():
        with Image.open(path) as im:
            upright([_fit(im)])[0].save(out)
    return [out]


def pdf_page_texts(path: Path, n_pages: int) -> list[str]:
    """The text layer of each page of a typed PDF ("" for photos, scans and unreadable files), one string per
    rendered page so the two lists stay aligned."""
    texts: list[str] = []
    if path.suffix.lower() in PDF_EXT:
        try:
            with pymupdf.open(path) as doc:
                texts = [page.get_text() for page in doc]
        except Exception:  # noqa: BLE001 - the text is only a check; the images are what is read
            texts = []
    return (texts + [""] * n_pages)[:n_pages]


def render_submission(sub: Submission, cache_dir: Path) -> Submission:
    sub.pages = [p for f in sub.files for p in render_file(f, cache_dir / sub.student_id)]
    return sub


def safe_extract_zip(zip_path: Path, dest: Path) -> list[Path]:
    """Unpack a zip into dest, refusing any member whose path would land outside dest ("zip slip")."""
    import zipfile

    dest = dest.resolve()
    out_files = []
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            out = (dest / m.filename).resolve()
            if m.is_dir() or dest not in out.parents:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(m))
            out_files.append(out)
    return out_files


def save_upload(name: str, data: bytes, dest: Path) -> list[Path]:
    """Store one uploaded file under dest (zips are unpacked safely). `name` may hold a relative path such as
    'Section A/Ali/page1.jpg' when a whole folder is uploaded, because the subfolders say which photos belong
    to one student. '..' and absolute parts are dropped, so nothing can be written outside dest."""
    from pathlib import PurePosixPath

    dest = Path(dest).resolve()
    parts = [p for p in PurePosixPath(name.replace("\\", "/")).parts if p not in ("", ".", "..", "/")]
    target = dest.joinpath(*parts) if parts else dest / "upload"
    if dest not in target.resolve().parents:
        target = dest / target.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    if target.suffix.lower() == ".zip":
        files = safe_extract_zip(target, dest)
        target.unlink()
        return files
    return [target]
