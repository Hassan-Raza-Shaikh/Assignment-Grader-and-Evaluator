"""Unit tests for Phase 2 baseline model components, losses, and latency helpers."""

import torch

from gradeai.evaluation.latency import count_parameters, model_size_mb, time_per_sample
from gradeai.models.grader import build_model, load_checkpoint, save_checkpoint
from gradeai.models.scoring_head import OrdinalHead, expected_marks
from gradeai.training.losses import build_loss, compute_class_weights
from gradeai.utils.config import load_config


def test_ordinal_head_and_expected_marks():
    head = OrdinalHead(in_dim=16, num_levels=5, hidden_dim=8, dropout=0.0)
    x = torch.randn(3, 16)
    logits = head(x)
    assert logits.shape == (3, 5)

    probs = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]])
    marks = expected_marks(probs, torch.tensor([4.0, 5.0]))
    assert torch.allclose(marks, torch.tensor([2.0, 5.0]))


def test_weighted_loss_balances_rare_classes():
    w = compute_class_weights([4, 4, 4, 4, 0], num_levels=5)
    assert w.shape == (5,)
    assert w[0] > w[4]
    loss_fn = build_loss("weighted_cross_entropy", train_levels=[4, 4, 4, 4, 0], num_levels=5)
    assert loss_fn.weight is not None


def test_minilm_build_save_load_and_latency(tmp_path):
    cfg = load_config("experiments/baseline_minilm.yaml")
    model = build_model(cfg)
    params = count_parameters(model)
    assert params["total_params"] <= 25_000_000

    ckpt = save_checkpoint(model, cfg, tmp_path)
    assert model_size_mb(ckpt) > 0

    reloaded, loaded_cfg = load_checkpoint(tmp_path, device="cpu")
    assert loaded_cfg["name"] == "baseline_minilm"

    sample = {
        "input_ids": torch.ones((1, 16), dtype=torch.long),
        "attention_mask": torch.ones((1, 16), dtype=torch.long),
    }
    lat = time_per_sample(reloaded, sample, device="cpu", n_warmup=1, n_runs=3)
    assert lat["median_ms"] > 0
