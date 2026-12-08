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
import re
from dataclasses import dataclass, field
from pathlib import Path

import pillow_heif
import pymupdf
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()  # iPhone photos are .HEIC by default

PDF_EXT = {".pdf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".heic", ".heif"}
SKIP_PARTS = {"__MACOSX", ".git"}
MAX_SIDE = 1800  # px; enough for handwriting, small enough for a local VLM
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


def render_file(path: Path, out_dir: Path) -> list[Path]:
    """Render one PDF or image into PNG page images inside out_dir (cached by file content)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:12]
    if path.suffix.lower() in PDF_EXT:
        existing = sorted(out_dir.glob(f"{digest}_p*.png"))
        if existing:
            return existing
        pages = []
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc):
                pix = page.get_pixmap(dpi=PDF_DPI)
                img = _fit(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
                out = out_dir / f"{digest}_p{i + 1:03d}.png"
                img.save(out)
                pages.append(out)
        return pages
    out = out_dir / f"{digest}.png"
    if not out.exists():
        with Image.open(path) as im:
            _fit(im).save(out)
    return [out]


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
