"""Training and evaluation loops for GradeAI (spec §12)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from gradeai.data.dataset import GradingCollator, GradingDataset
from gradeai.data.shifted import load_shifted_test
from gradeai.evaluation.latency import count_parameters, model_size_mb, time_per_sample
from gradeai.evaluation.metrics import all_metrics
from gradeai.models.grader import GraderModel, build_model, load_checkpoint, save_checkpoint
from gradeai.models.scoring_head import expected_marks
from gradeai.training.losses import build_loss
from gradeai.utils.paths import DATA_DIR, RESULTS_DIR, ROOT
from gradeai.utils.seed import set_seed


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _forward_model(model: GraderModel, batch: dict[str, Any], device: str | torch.device) -> torch.Tensor:
    return model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        token_type_ids=batch["token_type_ids"].to(device) if batch.get("token_type_ids") is not None else None,
        images=batch["images"].to(device) if "images" in batch else None,
        has_image=batch["has_image"].to(device) if "has_image" in batch else None,
        ref_input_ids=batch["ref_input_ids"].to(device) if batch.get("ref_input_ids") is not None else None,
        ref_attention_mask=batch["ref_attention_mask"].to(device) if batch.get("ref_attention_mask") is not None else None,
        ref_token_type_ids=batch["ref_token_type_ids"].to(device) if batch.get("ref_token_type_ids") is not None else None,
    )


def _eval_outputs_to_metrics(
    logits_np: np.ndarray,
    true_lvl_np: np.ndarray,
    true_m_np: np.ndarray,
    max_m_np: np.ndarray,
    all_ids: list[str],
    head_type: str,
    num_levels: int,
) -> tuple[dict[str, float], pd.DataFrame]:
    logits_t = torch.from_numpy(logits_np)
    max_m_t = torch.from_numpy(max_m_np)
    if head_type == "ordinal":
        probs_t = torch.softmax(logits_t, dim=-1)
        probs_np = probs_t.numpy()
        pred_lvl_np = probs_np.argmax(axis=1)
        pred_m_np = expected_marks(probs_t, max_m_t).numpy()
    else:
        frac = logits_t.clamp(0.0, 1.0)
        pred_lvl_t = torch.round(frac * (num_levels - 1)).long()
        pred_lvl_np = pred_lvl_t.numpy()
        pred_m_np = (frac * max_m_t).numpy()
        probs_t = torch.zeros((len(frac), num_levels))
        probs_t.scatter_(1, pred_lvl_t.unsqueeze(1), 1.0)
        probs_np = probs_t.numpy()

    metrics = all_metrics(
        levels_true=true_lvl_np,
        levels_pred=pred_lvl_np,
        probs=probs_np if head_type == "ordinal" else None,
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
    encoding_mode: str = "cross_encoder",
) -> tuple[dict[str, float], pd.DataFrame]:
    """Run end-to-end inference over `df` and return (metrics_dict, predictions_df)."""
    model.eval()
    ds = GradingDataset(df, use_image=use_image)
    collator = GradingCollator(
        tokenizer=tokenizer,
        max_length=max_length,
        use_image=use_image,
        encoding_mode=encoding_mode,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    all_logits, all_true_levels, all_true_marks, all_max_marks, all_ids = [], [], [], [], []
    for batch in loader:
        logits = _forward_model(model, batch, device)
        if logits.dim() == 1:
            logits = logits.unsqueeze(-1)
        all_logits.append(logits.cpu().numpy())
        all_true_levels.append(batch["labels"].numpy())
        all_true_marks.append(batch["human_marks"].numpy())
        all_max_marks.append(batch["max_marks"].numpy())
        all_ids.extend(batch["example_ids"])

    return _eval_outputs_to_metrics(
        logits_np=np.concatenate(all_logits, axis=0),
        true_lvl_np=np.concatenate(all_true_levels, axis=0),
        true_m_np=np.concatenate(all_true_marks, axis=0),
        max_m_np=np.concatenate(all_max_marks, axis=0),
        all_ids=all_ids,
        head_type=model.head_type,
        num_levels=num_levels,
    )


@torch.no_grad()
def extract_split_features(
    model: GraderModel,
    df: pd.DataFrame,
    tokenizer,
    cfg: dict[str, Any],
    split_name: str,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Extract and disk-cache frozen encoder features for fast multi-seed CPU training."""
    mcfg = cfg["model"]
    use_image = bool(mcfg.get("use_image", False))
    fusion_type = str(mcfg.get("fusion", "concat"))
    encoding_mode = str(mcfg.get("encoding_mode", "cross_encoder"))
    max_length = int(mcfg["max_length"])

    key_str = f"{mcfg['text_encoder']}|{encoding_mode}|{max_length}|{use_image}|{fusion_type if use_image else 'none'}|{split_name}|{len(df)}"
    cache_id = hashlib.sha1(key_str.encode("utf-8")).hexdigest()[:12]
    cache_path = DATA_DIR / "interim" / "feature_cache" / f"{split_name}_{cache_id}.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    model.eval()
    ds = GradingDataset(df, use_image=use_image)
    collator = GradingCollator(
        tokenizer=tokenizer,
        max_length=max_length,
        use_image=use_image,
        encoding_mode=encoding_mode,
    )
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collator)

    text_feats, vis_feats, has_imgs = [], [], []
    labels, max_marks, human_marks, ids = [], [], [], []
    for batch in loader:
        h_text = model.text_encoder(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            token_type_ids=batch["token_type_ids"].to(device) if batch.get("token_type_ids") is not None else None,
            ref_input_ids=batch["ref_input_ids"].to(device) if batch.get("ref_input_ids") is not None else None,
            ref_attention_mask=batch["ref_attention_mask"].to(device) if batch.get("ref_attention_mask") is not None else None,
            ref_token_type_ids=batch["ref_token_type_ids"].to(device) if batch.get("ref_token_type_ids") is not None else None,
        )
        text_feats.append(h_text.cpu())
        if use_image and model.visual_encoder is not None:
            imgs = batch["images"].to(device)
            hv = model.visual_encoder.forward_spatial(imgs) if fusion_type == "attention" else model.visual_encoder(imgs)
            vis_feats.append(hv.cpu())
            has_imgs.append(batch["has_image"].cpu())
        labels.append(batch["labels"])
        max_marks.append(batch["max_marks"])
        human_marks.append(batch["human_marks"])
        ids.extend(batch["example_ids"])

    payload: dict[str, Any] = {
        "h_text": torch.cat(text_feats, dim=0),
        "h_vis": torch.cat(vis_feats, dim=0) if vis_feats else None,
        "has_image": torch.cat(has_imgs, dim=0) if has_imgs else None,
        "labels": torch.cat(labels, dim=0),
        "max_marks": torch.cat(max_marks, dim=0),
        "human_marks": torch.cat(human_marks, dim=0),
        "example_ids": ids,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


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

    mcfg = cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(mcfg["text_encoder"])
    max_length = int(mcfg["max_length"])
    batch_size = int(cfg["train"]["batch_size"])
    num_levels = int(cfg["data"]["num_levels"])
    use_image = bool(mcfg.get("use_image", False))
    encoding_mode = str(mcfg.get("encoding_mode", "cross_encoder"))
    freeze_backbone = bool(mcfg.get("freeze_backbone", False))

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
    ckpt_path = run_dir / "model.pt"

    collator = GradingCollator(
        tokenizer=tokenizer,
        max_length=max_length,
        use_image=use_image,
        encoding_mode=encoding_mode,
    )

    if freeze_backbone:
        tr_feats = extract_split_features(model, train_df, tokenizer, cfg, "train", device=device)
        va_feats = extract_split_features(model, val_df, tokenizer, cfg, "val", device=device)

        tensors = [tr_feats["h_text"], tr_feats["labels"], tr_feats["max_marks"], tr_feats["human_marks"]]
        if tr_feats["h_vis"] is not None:
            tensors.extend([tr_feats["h_vis"], tr_feats["has_image"]])
        feat_loader = DataLoader(
            TensorDataset(*tensors),
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )

        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for fbatch in feat_loader:
                optimizer.zero_grad()
                ht, yb, mm, hm = fbatch[:4]
                hv = fbatch[4].to(device) if len(fbatch) > 4 else None
                hi = fbatch[5].to(device) if len(fbatch) > 5 else None
                logits = model.forward_from_features(ht.to(device), hv, has_image=hi)
                if model.head_type == "ordinal":
                    loss = loss_fn(logits, yb.to(device))
                else:
                    loss = loss_fn(logits, (hm / mm).to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item()) * len(yb)

            model.eval()
            with torch.no_grad():
                va_logits = model.forward_from_features(
                    va_feats["h_text"].to(device),
                    va_feats["h_vis"].to(device) if va_feats["h_vis"] is not None else None,
                    has_image=va_feats["has_image"].to(device) if va_feats["has_image"] is not None else None,
                )
                if va_logits.dim() == 1:
                    va_logits = va_logits.unsqueeze(-1)
            val_metrics, val_preds = _eval_outputs_to_metrics(
                logits_np=va_logits.cpu().numpy(),
                true_lvl_np=va_feats["labels"].numpy(),
                true_m_np=va_feats["human_marks"].numpy(),
                max_m_np=va_feats["max_marks"].numpy(),
                all_ids=va_feats["example_ids"],
                head_type=model.head_type,
                num_levels=num_levels,
            )
            train_loss = total_loss / max(len(train_df), 1)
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
    else:
        g = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            GradingDataset(train_df, use_image=use_image),
            batch_size=batch_size,
            shuffle=True,
            generator=g,
            collate_fn=collator,
        )
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                logits = _forward_model(model, batch, device)
                if model.head_type == "ordinal":
                    loss = loss_fn(logits, batch["labels"].to(device))
                else:
                    loss = loss_fn(logits, (batch["human_marks"] / batch["max_marks"]).to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item()) * len(batch["labels"])

            train_loss = total_loss / max(len(train_df), 1)
            val_metrics, val_preds = predict_dataframe(
                model, val_df, tokenizer, max_length=max_length, batch_size=batch_size,
                device=device, num_levels=num_levels, use_image=use_image, encoding_mode=encoding_mode,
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

    best_model, _ = load_checkpoint(run_dir, device="cpu")
    sample_pair = collator([GradingDataset(val_df, use_image=use_image)[0]])
    sample_inputs = {"input_ids": sample_pair["input_ids"], "attention_mask": sample_pair["attention_mask"]}
    for opt_k in ("token_type_ids", "ref_input_ids", "ref_attention_mask", "ref_token_type_ids", "images", "has_image"):
        if sample_pair.get(opt_k) is not None:
            sample_inputs[opt_k] = sample_pair[opt_k]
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
        encoding_mode=str(cfg["model"].get("encoding_mode", "cross_encoder")),
    )

    with open(run_path / f"metrics_{split}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    preds.to_csv(run_path / f"predictions_{split}.csv", index=False)
    print(f"[{run_path.name}] {split} metrics:", {k: round(v, 4) for k, v in metrics.items()})
    return metrics
