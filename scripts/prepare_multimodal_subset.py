"""Create a documented synthetic page-crop subset for Phase 3/4 multimodal experiments.

Renders typed student answers from a stratified subset of `data/processed/examples.parquet`
onto simulated scanned-page crops in `data/crops/rendered/` (clearly documented as synthetic
renders of real human-graded text answers per docs/data/data_inventory.md), and generates
sample synthetic diagram/math crops in `sample_data/crops/` for tests and demos.

Usage:
    python scripts/prepare_multimodal_subset.py
"""

from __future__ import annotations

import hashlib
import textwrap
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from gradeai.utils.paths import DATA_DIR, ROOT


def _render_text_crop(text: str, score_level: int, out_path: Path, size: tuple[int, int] = (320, 224)) -> None:
    """Render student answer text onto a slightly off-white simulated scan crop."""
    digest = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:4], 16)
    bg_shade = 244 + (digest % 8)
    img = Image.new("RGB", size, color=(bg_shade, bg_shade - 2, bg_shade - 5))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Subtle ruled paper lines
    for y in range(28, size[1], 22):
        draw.line([(10, y), (size[0] - 10, y)], fill=(222, 228, 236), width=1)

    wrapped = textwrap.wrap(text.strip(), width=44)[:8]
    y_pos = 14
    for line in wrapped:
        draw.text((14, y_pos), line, fill=(28, 36, 48), font=font)
        y_pos += 22

    # Subtle margin line
    draw.line([(8, 8), (8, size[1] - 8)], fill=(210, 180, 180), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _create_sample_diagrams() -> None:
    """Create clearly labelled synthetic diagram/math samples in sample_data/crops/."""
    sample_dir = ROOT / "sample_data" / "crops"
    sample_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()

    # 1. Synthetic neural network diagram (complete labels)
    img1 = Image.new("RGB", (320, 224), (250, 250, 252))
    d1 = ImageDraw.Draw(img1)
    d1.text((10, 8), "SYNTHETIC DIAGRAM: MLP Architecture", fill=(20, 40, 80), font=font)
    for lx, label in [(50, "Input"), (160, "Hidden"), (270, "Output")]:
        d1.text((lx - 18, 30), label, fill=(20, 20, 20), font=font)
        for ly in [70, 120, 170]:
            d1.ellipse([lx - 12, ly - 12, lx + 12, ly + 12], outline=(30, 90, 170), width=2)
    for y1 in [70, 120, 170]:
        for y2 in [70, 120, 170]:
            d1.line([(62, y1), (148, y2)], fill=(120, 140, 160), width=1)
            d1.line([(172, y1), (258, y2)], fill=(120, 140, 160), width=1)
    img1.save(sample_dir / "synthetic_nn_diagram_complete.png")

    # 2. Synthetic neural network diagram (missing labels & connections)
    img2 = Image.new("RGB", (320, 224), (250, 250, 252))
    d2 = ImageDraw.Draw(img2)
    d2.text((10, 8), "SYNTHETIC DIAGRAM: Incomplete", fill=(120, 40, 40), font=font)
    for lx in [60, 250]:
        for ly in [80, 150]:
            d2.ellipse([lx - 12, ly - 12, lx + 12, ly + 12], outline=(160, 60, 60), width=2)
    img2.save(sample_dir / "synthetic_nn_diagram_incomplete.png")

    # 3. Synthetic math working crop
    img3 = Image.new("RGB", (320, 224), (248, 246, 240))
    d3 = ImageDraw.Draw(img3)
    d3.text((14, 12), "SYNTHETIC MATH WORKING", fill=(30, 30, 30), font=font)
    d3.text((18, 48), "Given: f(x) = x^2 - 1", fill=(20, 40, 90), font=font)
    d3.text((18, 82), "Factor: (x - 1)(x + 1) = 0", fill=(20, 40, 90), font=font)
    d3.text((18, 116), "Roots: x = 1, x = -1", fill=(20, 90, 40), font=font)
    img3.save(sample_dir / "synthetic_math_working.png")


def main() -> None:
    examples_path = DATA_DIR / "processed" / "examples.parquet"
    df = pd.read_parquet(examples_path)

    # Select ~600 rows stratified by split (420 train / 90 val / 90 test) deterministically.
    targets = {"train": 420, "val": 90, "test": 90}
    selected_idx = []
    for split_name, n_take in targets.items():
        sub = df[df["split"] == split_name]
        picked = sub.sample(n=min(n_take, len(sub)), random_state=42)
        selected_idx.extend(picked.index.tolist())

    selected_set = set(selected_idx)
    crops_dir = DATA_DIR / "crops" / "rendered"
    rel_paths = []
    for idx, row in df.iterrows():
        if idx in selected_set:
            fname = hashlib.sha1(str(row["example_id"]).encode("utf-8")).hexdigest()[:12] + ".png"
            out_path = crops_dir / fname
            _render_text_crop(str(row["answer_text"]), int(row["score_level"]), out_path)
            rel_paths.append(f"crops/rendered/{fname}")
        else:
            rel_paths.append(None)

    df["answer_image_path"] = rel_paths
    df.to_parquet(examples_path, index=False)
    _create_sample_diagrams()

    counts = df[df["answer_image_path"].notna()]["split"].value_counts().to_dict()
    print(f"Rendered {sum(p is not None for p in rel_paths)} synthetic answer crops -> {crops_dir}")
    print("Crops by split:", counts)


if __name__ == "__main__":
    main()
