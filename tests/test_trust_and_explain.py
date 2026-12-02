"""Unit tests for Phase 5: calibration, review policy, perturbations, Captum, Grad-CAM."""

from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from gradeai.evaluation.calibration import (
    apply_temperature,
    choose_threshold,
    fit_temperature,
    high_cost_error_mask,
    high_cost_recall,
    plot_risk_coverage,
    reliability_diagram,
)
from gradeai.evaluation.metrics import ece
from gradeai.evaluation.robustness import (
    perturb_image_file,
    perturb_modality_removal,
    perturb_ocr_noise,
    perturb_paraphrase,
    perturb_truncation,
)
from gradeai.explain import compute_gradcam, explain_text_tokens, save_gradcam_overlay
from gradeai.grading.review_policy import evaluate_review_triggers
from gradeai.models.grader import build_model
from gradeai.models.visual_encoder import load_image_tensor
from gradeai.utils.config import load_config


def test_temperature_scaling_and_threshold_plots(tmp_path):
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 5, size=80)
    # Deliberately overconfident logits: 70% peak on true class, 30% peak on a wrong class.
    logits = np.full((80, 5), -2.0)
    for i, y in enumerate(labels):
        if rng.random() < 0.7:
            logits[i, y] = 3.0
        else:
            logits[i, (y + 1) % 5] = 3.0
    logits *= 2.0

    probs_before = apply_temperature(logits, 1.0)
    temp = fit_temperature(logits, labels)
    assert temp > 1.0
    probs_after = apply_temperature(logits, temp)
    assert ece(probs_after, labels) <= ece(probs_before, labels)

    conf = probs_after.max(axis=1)
    corr = (probs_after.argmax(axis=1) == labels).astype(int)
    thresh = choose_threshold(conf, corr, max_risk=0.35)
    assert 0.0 < thresh["threshold"] <= 1.0

    rel_png = reliability_diagram(probs_before, probs_after, labels, tmp_path / "rel.png")
    rc_png = plot_risk_coverage(conf, corr, tmp_path / "rc.png", chosen_threshold=thresh["threshold"])
    assert rel_png.exists() and rc_png.exists()


def test_high_cost_errors_and_review_triggers():
    hc = high_cost_error_mask([0, 4, 2, 3], [3, 0, 2, 4], num_levels=5)
    assert hc.tolist() == [True, True, False, False]
    assert high_cost_recall([0, 4], [3, 0], [True, False]) == 0.5

    res = evaluate_review_triggers(
        calibrated_confidence=0.45,
        threshold=0.70,
        ocr_confidence=0.50,
        ocr_min_confidence=0.65,
        segmentation_uncertain=True,
        answer_type="diagram",
        diagram_supported=False,
        verifier_equivalent=False,
        pred_score_frac=0.75,
        math_parse_failed=True,
        is_ood=True,
    )
    assert res["review_required"] is True
    assert len(res["reasons"]) == 7

    clean = evaluate_review_triggers(calibrated_confidence=0.92, threshold=0.70)
    assert clean["review_required"] is False and clean["reasons"] == []


def test_text_and_image_perturbations(tmp_path):
    sample_img = Path(__file__).resolve().parents[1] / "sample_data" / "crops" / "synthetic_nn_diagram_complete.png"
    ex = {
        "example_id": "ex1",
        "answer_text": "TCP provides reliable ordered delivery using acknowledgements and retransmissions.",
        "answer_image_path": str(sample_img),
    }
    noisy = perturb_ocr_noise(ex, severity=0.25, seed=0)
    assert noisy["answer_text"] != ex["answer_text"]

    trunc = perturb_truncation(ex, severity=0.5, seed=0)
    assert len(trunc["answer_text"].split()) < len(ex["answer_text"].split())

    para = perturb_paraphrase(ex, {"ex1": "TCP guarantees ordered packet delivery."}, severity=1.0)
    assert para["answer_text"] == "TCP guarantees ordered packet delivery."

    no_img = perturb_modality_removal(ex)
    assert no_img["answer_image_path"] is None

    blurred = perturb_image_file(ex, kind="blur", out_dir=tmp_path, severity=2.0)
    jpeg = perturb_image_file(ex, kind="jpeg", out_dir=tmp_path, severity=15)
    assert Path(blurred["answer_image_path"]).exists()
    assert Path(jpeg["answer_image_path"]).exists()


def test_captum_token_attribution_and_gradcam(tmp_path):
    cfg = load_config("experiments/ablation2_text_image.yaml")
    cfg["model"]["visual_pretrained"] = False
    model = build_model(cfg)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"])
    enc = tok("What is an MLP?", "Input hidden output layers.", return_tensors="pt")

    attr = explain_text_tokens(
        model,
        enc["input_ids"],
        enc["attention_mask"],
        token_type_ids=enc.get("token_type_ids"),
        tokenizer=tok,
        n_steps=4,
    )
    assert len(attr["token_attributions"]) == int(enc["attention_mask"].sum().item())

    sample_img = Path(__file__).resolve().parents[1] / "sample_data" / "crops" / "synthetic_nn_diagram_complete.png"
    img_t = load_image_tensor(sample_img)
    cam = compute_gradcam(
        model,
        enc["input_ids"],
        enc["attention_mask"],
        img_t,
        token_type_ids=enc.get("token_type_ids"),
    )
    assert cam.shape == (224, 224)
    assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0
    overlay = save_gradcam_overlay(sample_img, cam, tmp_path / "gradcam_overlay.png")
    assert overlay.exists()
