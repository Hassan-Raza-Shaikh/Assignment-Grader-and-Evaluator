from gradeai.utils.config import load_config


def test_ablation_changes_one_key():
    base = load_config("base.yaml")
    abl = load_config("experiments/ablation1_tinybert.yaml")
    assert abl["model"]["text_encoder"] != base["model"]["text_encoder"]
    assert abl["train"] == base["train"]


def test_chained_inherit():
    cfg = load_config("experiments/ablation3_attention_fusion.yaml")
    assert cfg["model"]["use_image"] is True
    assert cfg["model"]["fusion"] == "attention"
