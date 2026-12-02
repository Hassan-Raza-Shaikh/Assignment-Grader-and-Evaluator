"""Efficiency strategy 2: knowledge distillation (spec §13).

Teacher: best trained grader (frozen). Student: smaller encoder (e.g. TinyBERT_General_4L_312D).
Loss: alpha * CE(student, labels) + (1 - alpha) * T^2 * KL(log_softmax(student/T) || softmax(teacher/T)).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from gradeai.data.dataset import GradingCollator, GradingDataset
from gradeai.evaluation.latency import count_parameters, model_size_mb, time_per_sample
from gradeai.models.grader import build_model, load_checkpoint, save_checkpoint
from gradeai.training.train import _git_commit, predict_dataframe
from gradeai.utils.paths import RESULTS_DIR, ROOT
from gradeai.utils.seed import set_seed


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.5,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Blend ground-truth cross-entropy with temperature-scaled KL divergence to the teacher."""
    ce = F.cross_entropy(student_logits, labels)
    t = float(temperature)
    log_p_student = F.log_softmax(student_logits / t, dim=-1)
    p_teacher = F.softmax(teacher_logits / t, dim=-1)
    kl = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (t * t)
    return alpha * ce + (1.0 - alpha) * kl


def _collate_teacher_student(batch: list[dict[str, Any]], teacher_tok, student_tok, max_length: int, use_image: bool):
    t_col = GradingCollator(teacher_tok, max_length=max_length, use_image=use_image)
    s_col = GradingCollator(student_tok, max_length=max_length, use_image=use_image)
    return t_col(batch), s_col(batch)


def distill_student(
    teacher_run_dir: str | Path,
    student_cfg: dict[str, Any],
    seed: int = 0,
    alpha: float | None = None,
    temperature: float | None = None,
) -> Path:
    """Train a smaller student model via knowledge distillation from a saved teacher run."""
    set_seed(seed)
    start_utc = dt.datetime.now(dt.timezone.utc)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher, teacher_cfg = load_checkpoint(teacher_run_dir, device=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    dcfg = student_cfg.get("distill", {})
    alpha_val = float(alpha if alpha is not None else dcfg.get("alpha", 0.5))
    temp_val = float(temperature if temperature is not None else dcfg.get("temperature", 2.0))

    df = pd.read_parquet(ROOT / student_cfg["data"]["processed_path"])
    if "split" not in df.columns:
        split_df = pd.read_csv(ROOT / student_cfg["data"]["split_path"])
        df = df.merge(split_df[["example_id", "split"]], on="example_id", how="inner")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    teacher_tok = AutoTokenizer.from_pretrained(teacher_cfg["model"]["text_encoder"])
    student_tok = AutoTokenizer.from_pretrained(student_cfg["model"]["text_encoder"])
    max_length = int(student_cfg["model"]["max_length"])
    batch_size = int(student_cfg["train"]["batch_size"])
    num_levels = int(student_cfg["data"]["num_levels"])
    use_image = bool(student_cfg["model"].get("use_image", False))

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        GradingDataset(train_df, use_image=use_image),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=lambda b: _collate_teacher_student(b, teacher_tok, student_tok, max_length, use_image),
    )

    student = build_model(student_cfg).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=float(student_cfg["train"]["lr"]),
        weight_decay=float(student_cfg["train"]["weight_decay"]),
    )

    run_name = str(student_cfg.get("name", "distill_student"))
    run_id = f"{run_name}_seed{seed}_{start_utc.strftime('%Y%m%d-%H%M%S')}"
    results_root = Path(student_cfg.get("output", {}).get("results_dir", RESULTS_DIR))
    if not results_root.is_absolute():
        results_root = ROOT / results_root
    run_dir = results_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(student_cfg["train"]["epochs"])
    patience = int(student_cfg["train"]["early_stopping_patience"])
    best_qwk = -float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    ckpt_path = run_dir / "model.pt"

    for epoch in range(1, epochs + 1):
        student.train()
        total_loss = 0.0
        for t_batch, s_batch in train_loader:
            optimizer.zero_grad()
            with torch.no_grad():
                t_logits = teacher(
                    input_ids=t_batch["input_ids"].to(device),
                    attention_mask=t_batch["attention_mask"].to(device),
                    token_type_ids=t_batch["token_type_ids"].to(device) if t_batch["token_type_ids"] is not None else None,
                    images=t_batch["images"].to(device) if "images" in t_batch else None,
                    has_image=t_batch["has_image"].to(device) if "has_image" in t_batch else None,
                )
            s_logits = student(
                input_ids=s_batch["input_ids"].to(device),
                attention_mask=s_batch["attention_mask"].to(device),
                token_type_ids=s_batch["token_type_ids"].to(device) if s_batch["token_type_ids"] is not None else None,
                images=s_batch["images"].to(device) if "images" in s_batch else None,
                has_image=s_batch["has_image"].to(device) if "has_image" in s_batch else None,
            )
            loss = distillation_loss(s_logits, t_logits, s_batch["labels"].to(device), alpha=alpha_val, temperature=temp_val)
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(s_batch["labels"])

        val_metrics, _ = predict_dataframe(
            student, val_df, student_tok, max_length=max_length, batch_size=batch_size, device=device, num_levels=num_levels, use_image=use_image
        )
        val_qwk = float(val_metrics["qwk"])
        history.append({"epoch": epoch, "train_loss": round(total_loss / max(len(train_df), 1), 5), **{f"val_{k}": v for k, v in val_metrics.items()}})

        if val_qwk > best_qwk:
            best_qwk = val_qwk
            best_epoch = epoch
            best_val_metrics = val_metrics
            epochs_no_improve = 0
            ckpt_path = save_checkpoint(student, student_cfg, run_dir)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    best_student, _ = load_checkpoint(run_dir, device="cpu")
    s_col = GradingCollator(student_tok, max_length=max_length, use_image=use_image)
    sample_pair = s_col([GradingDataset(val_df, use_image=use_image)[0]])
    sample_inputs = {"input_ids": sample_pair["input_ids"], "attention_mask": sample_pair["attention_mask"]}
    if sample_pair["token_type_ids"] is not None:
        sample_inputs["token_type_ids"] = sample_pair["token_type_ids"]
    if "images" in sample_pair:
        sample_inputs["images"] = sample_pair["images"]
        sample_inputs["has_image"] = sample_pair["has_image"]
    cpu_latency = time_per_sample(best_student, sample_inputs, device="cpu", n_warmup=5, n_runs=50)

    end_utc = dt.datetime.now(dt.timezone.utc)
    meta = {
        "run_id": run_id,
        "name": run_name,
        "seed": seed,
        "teacher_run": str(teacher_run_dir),
        "distill": {"alpha": alpha_val, "temperature": temp_val},
        "git_commit": _git_commit(),
        "start_time_utc": start_utc.isoformat(),
        "end_time_utc": end_utc.isoformat(),
        "duration_sec": round((end_utc - start_utc).total_seconds(), 2),
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_qwk": best_qwk,
        "parameters": count_parameters(best_student),
        "model_size_mb": model_size_mb(ckpt_path),
        "latency_cpu": cpu_latency,
    }
    with open(run_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"val": best_val_metrics, "history": history}, f, indent=2)

    return run_dir
