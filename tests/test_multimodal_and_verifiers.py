"""Unit tests for Phase 3: multimodal fusion, parameter budget, SymPy math, Docker runner."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
from transformers import AutoTokenizer

from gradeai.data.dataset import GradingCollator, GradingDataset
from gradeai.evaluation.latency import count_parameters
from gradeai.grading.code_runner import build_docker_command, run_student_code
from gradeai.grading.math_verifier import check_equivalent, check_numeric
from gradeai.models.fusion import AttentionFusion, ConcatFusion
from gradeai.models.grader import build_model
from gradeai.utils.config import load_config


def test_concat_and_attention_fusion_handle_missing_images():
    h_text = torch.randn(2, 384)
    h_vis_vec = torch.randn(2, 576)
    h_vis_patches = torch.randn(2, 49, 576)
    has_img = torch.tensor([True, False])

    concat = ConcatFusion(text_dim=384, visual_dim=576, out_dim=384)
    assert concat(h_text, h_vis_vec, has_image=has_img).shape == (2, 384)
    assert concat(h_text, None).shape == (2, 384)

    attn = AttentionFusion(text_dim=384, visual_dim=576, out_dim=384)
    out = attn(h_text, h_vis_patches, has_image=has_img)
    assert out.shape == (2, 384)
    assert attn.last_attn_weights.shape == (2, 49)
    assert attn(h_text, None).shape == (2, 384)


def test_multimodal_models_stay_under_25m_params():
    for cfg_name in ("experiments/ablation2_text_image.yaml", "experiments/ablation3_attention_fusion.yaml"):
        cfg = load_config(cfg_name)
        cfg["model"]["visual_pretrained"] = False
        model = build_model(cfg)
        params = count_parameters(model)
        assert params["total_params"] <= 25_000_000

        logits = model(
            input_ids=torch.ones((2, 12), dtype=torch.long),
            attention_mask=torch.ones((2, 12), dtype=torch.long),
            images=torch.randn(2, 3, 224, 224),
            has_image=torch.tensor([True, False]),
        )
        assert logits.shape == (2, 5)


def test_dataset_collates_real_and_missing_images():
    sample_img = Path(__file__).resolve().parents[1] / "sample_data" / "crops" / "synthetic_nn_diagram_complete.png"
    df = pd.DataFrame(
        [
            {
                "example_id": "ex1",
                "question_text": "Draw an MLP.",
                "rubric_criterion": "Labels",
                "reference_answer": "Input, hidden, output",
                "answer_text": "See diagram.",
                "answer_image_path": str(sample_img),
                "score_level": 4,
                "max_marks": 2.0,
                "human_marks": 2.0,
            },
            {
                "example_id": "ex2",
                "question_text": "Explain stack.",
                "rubric_criterion": "Definition",
                "reference_answer": "LIFO",
                "answer_text": "Last in first out.",
                "answer_image_path": None,
                "score_level": 4,
                "max_marks": 2.0,
                "human_marks": 2.0,
            },
        ]
    )
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    collator = GradingCollator(tok, max_length=64, use_image=True)
    batch = collator([GradingDataset(df, use_image=True)[0], GradingDataset(df, use_image=True)[1]])
    assert batch["images"].shape == (2, 3, 224, 224)
    assert batch["has_image"].tolist() == [True, False]


def test_math_verifier_equivalence_numeric_and_parse_error():
    eq1 = check_equivalent("x^2 - 1", "(x - 1)(x + 1)")
    assert eq1["parsed"] is True and eq1["equivalent"] is True and eq1["review_required"] is False

    eq2 = check_equivalent("2x + 4 = 0", "x = -2")
    assert eq2["parsed"] is True and eq2["equivalent"] is True

    neq = check_equivalent("x + 1", "x + 2")
    assert neq["parsed"] is True and neq["equivalent"] is False

    bad = check_equivalent("x + * )", "x + 1")
    assert bad["parsed"] is False and bad["equivalent"] is None and bad["review_required"] is True

    num = check_numeric("sqrt(2)", 1.41421, rel_tol=1e-3)
    assert num["parsed"] is True and num["equivalent"] is True


def test_code_runner_docker_flags_and_timeout(tmp_path):
    cmd = build_docker_command(tmp_path)
    joined = " ".join(cmd)
    for flag in ("--rm", "--network none", "--memory 256m", "--cpus 0.5", "--pids-limit 64", "--read-only", "--pull never"):
        assert flag in joined

    with patch("gradeai.grading.code_runner.shutil.which", return_value="docker"):
        with patch("gradeai.grading.code_runner.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd, 5.0)):
            res = run_student_code("while True: pass", [{"function": "f", "expected": 1}], timeout_sec=5.0)
            assert res["timed_out"] is True and res["review_required"] is True

        fake_proc = subprocess.CompletedProcess(
            cmd, returncode=0, stdout='{"import_error": null, "results": [{"case": 0, "passed": true}]}\n', stderr=""
        )
        with patch("gradeai.grading.code_runner.subprocess.run", return_value=fake_proc):
            res = run_student_code("def add(a, b): return a + b", [{"function": "add", "args": [1, 2], "expected": 3}])
            assert res["passed_count"] == 1 and res["total_count"] == 1 and res["review_required"] is False


def test_code_runner_reports_missing_image():
    missing = subprocess.CompletedProcess(["docker"], returncode=1, stdout="", stderr="No such image")
    with patch("gradeai.grading.code_runner.shutil.which", return_value="docker"):
        with patch("gradeai.grading.code_runner.subprocess.run", return_value=missing):
            res = run_student_code("def f(): return 1", [{"function": "f", "expected": 1}])
    assert res["timed_out"] is False and res["review_required"] is True
    assert "docker pull" in res["stderr"]


def test_code_runner_kills_container_on_timeout(tmp_path):
    assert "--name box1" in " ".join(build_docker_command(tmp_path, name="box1"))
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, 5.0)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    with patch("gradeai.grading.code_runner.shutil.which", return_value="docker"):
        with patch("gradeai.grading.code_runner.subprocess.run", side_effect=fake_run):
            res = run_student_code("while True: pass", [{"function": "f", "expected": 1}])
    assert res["timed_out"] is True
    assert any(c[:2] == ["docker", "kill"] for c in calls)
