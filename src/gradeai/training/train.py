"""Training and evaluation loops for GradeAI (spec §12)."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from gradeai.data.dataset import GradingCollator, GradingDataset
from gradeai.data.shifted import load_shifted_test
from gradeai.evaluation.latency import count_parameters, model_size_mb, time_per_sample
from gradeai.evaluation.metrics import all_metrics
from gradeai.models.grader import GraderModel, build_model, load_checkpoint, save_checkpoint
from gradeai.models.scoring_head import expected_marks
from gradeai.training.losses import build_loss
from gradeai.utils.paths import RESULTS_DIR, ROOT
from gradeai.utils.seed import set_seed


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True)
        return out.strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def predict_dataframe(
    model: GraderModel,
    df: pd.DataFrame,
    tokenizer,
    max_length: int,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
    num_levels: int = 5,
    use_image: bool = False,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Run inference over `df` and return (metrics_dict, predictions_df)."""
    model.eval()
    ds = GradingDataset(df, use_image=use_image)
    collator = GradingCollator(tokenizer=tokenizer, max_length=max_length, use_image=use_image)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    all_probs, all_logits, all_pred_levels, all_true_levels = [], [], [], []
    all_pred_marks, all_true_marks, all_ids = [], [], []

    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            token_type_ids=batch["token_type_ids"].to(device) if batch["token_type_ids"] is not None else None,
            images=batch["images"].to(device) if "images" in batch else None,
            has_image=batch["has_image"].to(device) if "has_image" in batch else None,
        )
        max_m = batch["max_marks"].to(device)
        if model.head_type == "ordinal":
            probs = torch.softmax(logits, dim=-1)
            pred_lvl = torch.argmax(probs, dim=-1)
            pred_m = expected_marks(probs, max_m)
            logits_save = logits
        else:
            frac = logits.clamp(0.0, 1.0)
            pred_lvl = torch.round(frac * (num_levels - 1)).long()
            pred_m = frac * max_m
            probs = torch.zeros((len(frac), num_levels), device=device)
            probs.scatter_(1, pred_lvl.unsqueeze(1), 1.0)
            logits_save = torch.zeros_like(probs)

        all_probs.append(probs.cpu().numpy())
        all_logits.append(logits_save.cpu().numpy())
        all_pred_levels.append(pred_lvl.cpu().numpy())
        all_true_levels.append(batch["labels"].numpy())
        all_pred_marks.append(pred_m.cpu().numpy())
        all_true_marks.append(batch["human_marks"].numpy())
        all_ids.extend(batch["example_ids"])

    probs_np = np.concatenate(all_probs, axis=0)
    logits_np = np.concatenate(all_logits, axis=0)
    pred_lvl_np = np.concatenate(all_pred_levels, axis=0)
    true_lvl_np = np.concatenate(all_true_levels, axis=0)
    pred_m_np = np.concatenate(all_pred_marks, axis=0)
    true_m_np = np.concatenate(all_true_marks, axis=0)

    metrics = all_metrics(
        levels_true=true_lvl_np,
        levels_pred=pred_lvl_np,
        probs=probs_np if model.head_type == "ordinal" else None,
        marks_true=true_m_np,
        marks_pred=pred_m_np,
    )

    pred_df = pd.DataFrame(
        {
            "example_id": all_ids,
            "true_level": true_lvl_np,
            "pred_level": pred_lvl_np,
            "true_marks": true_m_np,
            "pred_marks": pred_m_np,
            "confidence": probs_np.max(axis=1),
        }
    )
    for k in range(probs_np.shape[1]):
        pred_df[f"prob_{k}"] = probs_np[:, k]
    for k in range(logits_np.shape[1]):
        pred_df[f"logit_{k}"] = logits_np[:, k]
    return metrics, pred_df


def train(cfg: dict[str, Any], seed: int = 0) -> Path:
    """Train one config + seed with early stopping on validation QWK. Returns run_dir."""
    set_seed(seed)
    start_utc = dt.datetime.now(dt.timezone.utc)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed_path = ROOT / cfg["data"]["processed_path"]
    df = pd.read_parquet(processed_path)
    if "split" not in df.columns:
        split_df = pd.read_csv(ROOT / cfg["data"]["split_path"])
        df = df.merge(split_df[["example_id", "split"]], on="example_id", how="inner")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"])
    max_length = int(cfg["model"]["max_length"])
    batch_size = int(cfg["train"]["batch_size"])
    num_levels = int(cfg["data"]["num_levels"])
    use_image = bool(cfg["model"].get("use_image", False))

    collator = GradingCollator(tokenizer=tokenizer, max_length=max_length, use_image=use_image)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        GradingDataset(train_df, use_image=use_image),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collator,
    )

    model = build_model(cfg).to(device)
    loss_fn = build_loss(
        loss_name=str(cfg["train"]["loss"]),
        train_levels=train_df["score_level"].to_numpy(),
        num_levels=num_levels,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    run_name = str(cfg.get("name", "run"))
    run_id = f"{run_name}_seed{seed}_{start_utc.strftime('%Y%m%d-%H%M%S')}"
    results_root = Path(cfg.get("output", {}).get("results_dir", RESULTS_DIR))
    if not results_root.is_absolute():
        results_root = ROOT / results_root
    run_dir = results_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(cfg["train"]["epochs"])
    patience = int(cfg["train"]["early_stopping_patience"])
    best_qwk = -float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    best_val_preds: pd.DataFrame | None = None
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                token_type_ids=batch["token_type_ids"].to(device) if batch["token_type_ids"] is not None else None,
                images=batch["images"].to(device) if "images" in batch else None,
                has_image=batch["has_image"].to(device) if "has_image" in batch else None,
            )
            if model.head_type == "ordinal":
                loss = loss_fn(logits, batch["labels"].to(device))
            else:
                target_frac = (batch["human_marks"] / batch["max_marks"]).to(device)
                loss = loss_fn(logits, target_frac)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch["labels"])

        train_loss = total_loss / max(len(train_df), 1)
        val_metrics, val_preds = predict_dataframe(
            model,
            val_df,
            tokenizer,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            num_levels=num_levels,
            use_image=use_image,
        )
        val_qwk = float(val_metrics["qwk"])
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), **{f"val_{k}": v for k, v in val_metrics.items()}})
        print(f"[{run_id}] epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_qwk={val_qwk:.4f} | val_mae={val_metrics['mae']:.4f}")

        if val_qwk > best_qwk:
            best_qwk = val_qwk
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_val_preds = val_preds
            epochs_no_improve = 0
            ckpt_path = save_checkpoint(model, cfg, run_dir)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[{run_id}] early stopping at epoch {epoch} (best epoch {best_epoch}, val_qwk={best_qwk:.4f})")
                break

    # Benchmark latency on best checkpoint at batch size 1 (DECISIONS D5).
    best_model, _ = load_checkpoint(run_dir, device="cpu")
    sample_pair = collator([GradingDataset(val_df, use_image=use_image)[0]])
    sample_inputs = {
        "input_ids": sample_pair["input_ids"],
        "attention_mask": sample_pair["attention_mask"],
    }
    if sample_pair["token_type_ids"] is not None:
        sample_inputs["token_type_ids"] = sample_pair["token_type_ids"]
    if "images" in sample_pair:
        sample_inputs["images"] = sample_pair["images"]
        sample_inputs["has_image"] = sample_pair["has_image"]
    cpu_latency = time_per_sample(best_model, sample_inputs, device="cpu", n_warmup=5, n_runs=50)

    end_utc = dt.datetime.now(dt.timezone.utc)
    meta = {
        "run_id": run_id,
        "name": run_name,
        "seed": seed,
        "git_commit": _git_commit(),
        "start_time_utc": start_utc.isoformat(),
        "end_time_utc": end_utc.isoformat(),
        "duration_sec": round((end_utc - start_utc).total_seconds(), 2),
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_qwk": best_qwk,
        "parameters": count_parameters(best_model),
        "model_size_mb": model_size_mb(ckpt_path),
        "latency_cpu": cpu_latency,
    }
    with open(run_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"val": best_val_metrics, "history": history}, f, indent=2)
    if best_val_preds is not None:
        best_val_preds.to_csv(run_dir / "val_predictions.csv", index=False)

    return run_dir


def evaluate_run(run_dir: str | Path, split: str = "test") -> dict[str, float]:
    """Evaluate a saved run on val, test, or (once, at the end) the locked shifted set."""
    run_path = Path(run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(run_path, device=device)

    if split == "shifted":
        df = load_shifted_test(purpose=f"evaluate {run_path.name}")
    else:
        df = pd.read_parquet(ROOT / cfg["data"]["processed_path"])
        if "split" not in df.columns:
            split_df = pd.read_csv(ROOT / cfg["data"]["split_path"])
            df = df.merge(split_df[["example_id", "split"]], on="example_id", how="inner")
        df = df[df["split"] == split].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"])
    metrics, preds = predict_dataframe(
        model=model,
        df=df,
        tokenizer=tokenizer,
        max_length=int(cfg["model"]["max_length"]),
        batch_size=int(cfg["train"]["batch_size"]),
        device=device,
        num_levels=int(cfg["data"]["num_levels"]),
        use_image=bool(cfg["model"].get("use_image", False)),
    )

    with open(run_path / f"metrics_{split}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    preds.to_csv(run_path / f"predictions_{split}.csv", index=False)
    print(f"[{run_path.name}] {split} metrics:", {k: round(v, 4) for k, v in metrics.items()})
    return metrics
