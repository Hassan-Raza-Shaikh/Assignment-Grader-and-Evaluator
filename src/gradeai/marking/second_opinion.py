"""The trained neural scorer (D6/D7) as an independent second opinion on each answer (DECISIONS D9).

It reads the same transcribed text the VLM graded and predicts a score level per rubric criterion.
Big disagreements with the VLM are flagged for the instructor. It never sets marks itself.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from gradeai.data.dataset import format_prompt_pair
from gradeai.evaluation.calibration import apply_temperature
from gradeai.marking.schemas import Question
from gradeai.models.grader import load_checkpoint
from gradeai.models.scoring_head import expected_marks
from gradeai.utils.paths import RESULTS_DIR

TRUST_SUMMARIES = [RESULTS_DIR / "summary" / "finetune" / "trust_summary.json",
                   RESULTS_DIR / "summary" / "trust_summary.json"]


def default_run() -> tuple[Path, float] | None:
    """The final model chosen by validation (with its fitted temperature), if its weights are here."""
    for p in TRUST_SUMMARIES:
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            run = RESULTS_DIR / str(d.get("final_run_id", ""))
            if (run / "model.pt").exists():
                return run, float(d.get("temperature", 1.0))
    return None


class TrainedScorer:
    def __init__(self, run_dir: str | Path, temperature: float = 1.0, device: str = "cpu") -> None:
        self.model, self.cfg = load_checkpoint(Path(run_dir), device=device)
        self.model.eval()
        self.tok = AutoTokenizer.from_pretrained(self.cfg["model"]["text_encoder"])
        self.max_length = int(self.cfg["model"]["max_length"])
        self.mode = str(self.cfg["model"].get("encoding_mode", "cross_encoder"))
        self.use_image = bool(self.cfg["model"].get("use_image", False))
        self.temperature = temperature
        self.device = device
        self.name = Path(run_dir).name

    @torch.no_grad()
    def score_criterion(self, question: str, criterion: str, model_answer: str, answer: str, marks: float) -> float:
        a, b = format_prompt_pair({"question_text": question, "rubric_criterion": criterion,
                                   "reference_answer": model_answer, "answer_text": answer or "[EMPTY ANSWER]"})
        kw = {}
        if self.mode == "siamese":
            enc = self.tok([b], truncation=True, max_length=self.max_length, return_tensors="pt")
            ref = self.tok([a], truncation=True, max_length=self.max_length, return_tensors="pt")
            kw = {"ref_input_ids": ref["input_ids"], "ref_attention_mask": ref["attention_mask"],
                  "ref_token_type_ids": ref.get("token_type_ids")}
        else:
            enc = self.tok([a], [b], truncation=True, max_length=self.max_length, return_tensors="pt")
        if self.use_image:  # no crop available here: the model's "no image" path
            kw["images"] = torch.zeros((1, 3, 224, 224))
            kw["has_image"] = torch.tensor([False])
        logits = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                            token_type_ids=enc.get("token_type_ids"), **kw)
        if self.model.head_type == "ordinal":
            probs = torch.tensor(apply_temperature(logits.numpy(), self.temperature), dtype=torch.float32)
            return float(expected_marks(probs, torch.tensor([marks])).item())
        return float(logits.clamp(0, 1).item()) * marks

    def score_question(self, q: Question, answer: str) -> float:
        total = sum(self.score_criterion(q.text, c.description, q.model_answer, answer, c.marks) for c in q.criteria)
        return round(total * 4) / 4
