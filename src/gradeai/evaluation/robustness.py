"""Perturbation suite (spec §14.1).

Text perturbations: OCR-style character noise, truncation, and stored paraphrase lookup.
Image perturbations: Gaussian blur, JPEG compression, and modality removal.
Each example perturbation follows `f(example, severity, seed) -> example`.
"""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageFilter

from gradeai.utils.paths import DATA_DIR

_OCR_CONFUSIONS = {
    "o": "0",
    "O": "0",
    "0": "O",
    "l": "1",
    "I": "1",
    "1": "l",
    "s": "5",
    "S": "5",
    "e": "c",
    "a": "o",
    "m": "rn",
}


def perturb_ocr_noise(example: dict[str, Any], severity: float = 0.08, seed: int = 0) -> dict[str, Any]:
    """Inject realistic OCR character confusions/drops proportional to `severity`."""
    rng = random.Random(seed)
    out = dict(example)
    chars = []
    for ch in str(example["answer_text"]):
        if ch.isalnum() and rng.random() < severity:
            if ch in _OCR_CONFUSIONS:
                chars.append(_OCR_CONFUSIONS[ch])
            elif rng.random() < 0.35:
                continue  # dropped character
            else:
                chars.append(rng.choice("aeioubcdfg"))
        else:
            chars.append(ch)
    out["answer_text"] = "".join(chars) or " "
    return out


def perturb_truncation(example: dict[str, Any], severity: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """Drop the trailing `severity` fraction of words (simulating clipped extraction)."""
    out = dict(example)
    words = str(example["answer_text"]).split()
    keep = max(1, int(round(len(words) * max(0.05, 1.0 - severity))))
    out["answer_text"] = " ".join(words[:keep])
    return out


def perturb_paraphrase(
    example: dict[str, Any],
    paraphrase_map: dict[str, str],
    severity: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Swap answer_text from a pre-stored paraphrase lookup (never generated on the fly)."""
    out = dict(example)
    eid = str(example.get("example_id", ""))
    if severity > 0 and eid in paraphrase_map:
        out["answer_text"] = paraphrase_map[eid]
    return out


def perturb_modality_removal(example: dict[str, Any], severity: float = 1.0, seed: int = 0) -> dict[str, Any]:
    """Remove visual crop path to measure reliance on the visual modality."""
    out = dict(example)
    if severity > 0:
        out["answer_image_path"] = None
    return out


def _resolve_crop(rel_or_abs: Any) -> Path | None:
    if rel_or_abs is None or (isinstance(rel_or_abs, float) and pd.isna(rel_or_abs)):
        return None
    s = str(rel_or_abs).strip()
    if not s or s.lower() == "nan":
        return None
    p = Path(s)
    return p if p.is_absolute() else DATA_DIR / p


def perturb_image_file(
    example: dict[str, Any],
    kind: str,
    out_dir: Path,
    severity: float = 2.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Apply blur or low-quality JPEG compression to an image crop and return updated path."""
    out = dict(example)
    src = _resolve_crop(example.get("answer_image_path"))
    if src is None or not src.exists():
        return out

    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        rgb = img.convert("RGB")
        if kind == "blur":
            perturbed = rgb.filter(ImageFilter.GaussianBlur(radius=float(severity)))
            dst = out_dir / f"{src.stem}_blur.png"
            perturbed.save(dst)
        elif kind == "jpeg":
            buf = io.BytesIO()
            quality = max(5, min(95, int(severity)))
            rgb.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            perturbed = Image.open(buf).convert("RGB")
            dst = out_dir / f"{src.stem}_jpeg.jpg"
            perturbed.save(dst, quality=quality)
        else:
            raise ValueError(f"Unknown image perturbation '{kind}'")
    out["answer_image_path"] = str(dst)
    return out


def apply_perturbation_df(
    df: pd.DataFrame,
    kind: str,
    severity: float = 0.1,
    seed: int = 0,
    paraphrase_map: dict[str, str] | None = None,
    tmp_img_dir: Path | None = None,
) -> pd.DataFrame:
    """Apply a named perturbation deterministically across every row of `df`."""
    rows = df.to_dict(orient="records")
    perturbed = []
    for idx, row in enumerate(rows):
        row_seed = seed + idx
        if kind == "ocr_noise":
            perturbed.append(perturb_ocr_noise(row, severity=severity, seed=row_seed))
        elif kind == "truncation":
            perturbed.append(perturb_truncation(row, severity=severity, seed=row_seed))
        elif kind == "paraphrase":
            perturbed.append(perturb_paraphrase(row, paraphrase_map or {}, severity=severity, seed=row_seed))
        elif kind == "modality_removal":
            perturbed.append(perturb_modality_removal(row, severity=severity, seed=row_seed))
        elif kind in {"blur", "jpeg"}:
            out_dir = tmp_img_dir or (DATA_DIR / "interim" / f"perturb_{kind}")
            perturbed.append(perturb_image_file(row, kind=kind, out_dir=out_dir, severity=severity, seed=row_seed))
        else:
            raise ValueError(f"Unknown perturbation kind '{kind}'")
    return pd.DataFrame(perturbed)


def run_perturbation_suite(
    model,
    df: pd.DataFrame,
    tokenizer,
    cfg: dict[str, Any],
    device: str = "cpu",
    paraphrase_map: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Evaluate clean test metrics vs. standard text and image perturbations."""
    from gradeai.training.train import predict_dataframe

    max_len = int(cfg["model"]["max_length"])
    bs = int(cfg["train"]["batch_size"])
    num_levels = int(cfg["data"]["num_levels"])
    use_image = bool(cfg["model"].get("use_image", False))
    encoding_mode = str(cfg["model"].get("encoding_mode", "cross_encoder"))

    clean_m, _ = predict_dataframe(
        model, df, tokenizer, max_length=max_len, batch_size=bs, device=device, num_levels=num_levels, use_image=use_image, encoding_mode=encoding_mode
    )
    suite: list[tuple[str, float]] = [
        ("ocr_noise", 0.08),
        ("truncation", 0.50),
    ]
    if paraphrase_map:
        suite.append(("paraphrase", 1.0))
    if use_image:
        suite.extend([("blur", 2.0), ("jpeg", 15), ("modality_removal", 1.0)])

    records = [{"condition": "clean", **clean_m, "delta_qwk": 0.0, "delta_mae": 0.0}]
    for kind, sev in suite:
        p_df = apply_perturbation_df(df, kind=kind, severity=sev, seed=0, paraphrase_map=paraphrase_map)
        m, _ = predict_dataframe(
            model, p_df, tokenizer, max_length=max_len, batch_size=bs, device=device, num_levels=num_levels, use_image=use_image, encoding_mode=encoding_mode
        )
        records.append(
            {
                "condition": f"{kind}({sev})",
                **m,
                "delta_qwk": round(m["qwk"] - clean_m["qwk"], 4),
                "delta_mae": round(m["mae"] - clean_m["mae"], 4),
            }
        )
    return pd.DataFrame(records)
