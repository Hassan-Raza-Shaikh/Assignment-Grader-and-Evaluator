"""PyTorch Dataset and tokenization/image collator for answer x criterion grading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset

from gradeai.models.visual_encoder import load_image_tensor
from gradeai.utils.paths import DATA_DIR


def format_prompt_pair(row: pd.Series | dict[str, Any]) -> tuple[str, str]:
    """Pack (question, criterion, optional reference) as text_a and student answer as text_b."""
    q = str(row["question_text"]).strip()
    crit = str(row["rubric_criterion"]).strip()
    ref = str(row.get("reference_answer") or "").strip()
    ans = str(row["answer_text"]).strip()

    text_a = f"Question: {q} | Criterion: {crit}"
    if ref and ref.lower() != "nan":
        text_a += f" | Reference: {ref}"
    text_b = f"Student Answer: {ans}"
    return text_a, text_b


def _resolve_image_path(rel_or_abs: Any) -> Path | None:
    if rel_or_abs is None or (isinstance(rel_or_abs, float) and pd.isna(rel_or_abs)):
        return None
    s = str(rel_or_abs).strip()
    if not s or s.lower() == "nan":
        return None
    p = Path(s)
    if not p.is_absolute():
        p = DATA_DIR / p
    return p if p.exists() else None


class GradingDataset(Dataset):
    """In-memory Dataset backed by a common-schema DataFrame."""

    def __init__(self, df: pd.DataFrame, use_image: bool = False) -> None:
        self.df = df.reset_index(drop=True)
        self.use_image = use_image
        self.pairs = [format_prompt_pair(self.df.iloc[i]) for i in range(len(self.df))]
        self.labels = self.df["score_level"].astype(int).tolist()
        self.max_marks = self.df["max_marks"].astype(float).tolist()
        self.human_marks = self.df["human_marks"].astype(float).tolist()
        self.example_ids = self.df["example_id"].astype(str).tolist()
        self.image_paths = (
            self.df["answer_image_path"].tolist()
            if (use_image and "answer_image_path" in self.df.columns)
            else [None] * len(self.df)
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        text_a, text_b = self.pairs[idx]
        item: dict[str, Any] = {
            "example_id": self.example_ids[idx],
            "text_a": text_a,
            "text_b": text_b,
            "label": self.labels[idx],
            "max_marks": self.max_marks[idx],
            "human_marks": self.human_marks[idx],
        }
        if self.use_image:
            item["image_path"] = _resolve_image_path(self.image_paths[idx])
        return item


class GradingCollator:
    """Dynamic-padding tokenizer + optional image collator supporting cross_encoder & siamese modes."""

    def __init__(
        self,
        tokenizer,
        max_length: int = 160,
        use_image: bool = False,
        image_size: int = 224,
        encoding_mode: str = "cross_encoder",
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_image = use_image
        self.image_size = image_size
        self.encoding_mode = encoding_mode

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        texts_a = [b["text_a"] for b in batch]
        texts_b = [b["text_b"] for b in batch]

        if self.encoding_mode == "siamese":
            enc_ans = self.tokenizer(
                texts_b,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc_ref = self.tokenizer(
                texts_a,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            out: dict[str, Any] = {
                "input_ids": enc_ans["input_ids"],
                "attention_mask": enc_ans["attention_mask"],
                "token_type_ids": enc_ans.get("token_type_ids"),
                "ref_input_ids": enc_ref["input_ids"],
                "ref_attention_mask": enc_ref["attention_mask"],
                "ref_token_type_ids": enc_ref.get("token_type_ids"),
            }
        else:
            enc = self.tokenizer(
                texts_a,
                texts_b,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            out = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "token_type_ids": enc.get("token_type_ids"),
            }

        out["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        out["max_marks"] = torch.tensor([b["max_marks"] for b in batch], dtype=torch.float32)
        out["human_marks"] = torch.tensor([b["human_marks"] for b in batch], dtype=torch.float32)
        out["example_ids"] = [b["example_id"] for b in batch]

        if self.use_image:
            imgs = []
            has_img = []
            for b in batch:
                p = b.get("image_path")
                if p is not None:
                    imgs.append(load_image_tensor(p, image_size=self.image_size))
                    has_img.append(True)
                else:
                    imgs.append(torch.zeros((3, self.image_size, self.image_size), dtype=torch.float32))
                    has_img.append(False)
            out["images"] = torch.stack(imgs, dim=0)
            out["has_image"] = torch.tensor(has_img, dtype=torch.bool)
        return out
