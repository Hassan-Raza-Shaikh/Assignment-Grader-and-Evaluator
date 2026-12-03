"""Hybrid grading engine (spec Module E).

Combines the trained GraderModel, deterministic verifiers (SymPy math + Docker code sandbox),
calibrated confidence, and human-review routing. Refuses to grade unless rubric status == 'approved'.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

from gradeai.data.dataset import format_prompt_pair
from gradeai.evaluation.calibration import apply_temperature
from gradeai.grading.code_runner import run_student_code
from gradeai.grading.feedback import build_feedback
from gradeai.grading.math_verifier import check_equivalent, check_numeric
from gradeai.grading.review_policy import evaluate_review_triggers
from gradeai.models.grader import GraderModel, load_checkpoint
from gradeai.models.scoring_head import expected_marks
from gradeai.models.visual_encoder import load_image_tensor


@dataclass
class CriterionEvaluation:
    question_id: str
    rubric_criterion_id: str
    rubric_criterion: str
    max_marks: float
    ai_marks: float
    score_level: int
    confidence: float
    review_required: bool
    review_reasons: list[str]
    evidence_span: str
    page_number: int | None
    image_path: str | None
    verifier_result: dict[str, Any] | None
    justification: str
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GradingEngine:
    """End-to-end criterion-level grader enforcing rubric approval and grounded feedback."""

    def __init__(
        self,
        model: GraderModel,
        tokenizer,
        cfg: dict[str, Any],
        temperature: float = 1.0,
        confidence_threshold: float = 0.70,
        model_version: str = "local",
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.temperature = float(temperature)
        self.confidence_threshold = float(confidence_threshold)
        self.model_version = model_version
        self.device = torch.device(device)
        self.max_length = int(cfg["model"]["max_length"])
        self.use_image = bool(cfg["model"].get("use_image", False))
        self.encoding_mode = str(cfg["model"].get("encoding_mode", "cross_encoder"))

    @classmethod
    def from_run_dir(
        cls,
        run_dir: str | Path,
        temperature: float = 1.0,
        confidence_threshold: float = 0.70,
        device: str | torch.device = "cpu",
    ) -> "GradingEngine":
        run_path = Path(run_dir)
        model, cfg = load_checkpoint(run_path, device=device)
        tok = AutoTokenizer.from_pretrained(cfg["model"]["text_encoder"])
        return cls(
            model=model,
            tokenizer=tok,
            cfg=cfg,
            temperature=temperature,
            confidence_threshold=confidence_threshold,
            model_version=run_path.name,
            device=device,
        )

    def _run_verifier(self, criterion: dict[str, Any], answer_text: str) -> dict[str, Any] | None:
        vcfg = criterion.get("verifier")
        if not isinstance(vcfg, dict) or not vcfg.get("kind"):
            return None
        kind = vcfg["kind"]
        if kind == "sympy_equivalence":
            return check_equivalent(answer_text, str(vcfg.get("expected", "")))
        if kind == "numeric_tolerance":
            return check_numeric(
                answer_text,
                float(vcfg.get("expected", 0.0)),
                abs_tol=float(vcfg.get("tolerance", 1e-3)),
            )
        if kind == "code_tests":
            cases = vcfg.get("test_cases") or []
            return run_student_code(answer_text, cases)
        return None

    @torch.no_grad()
    def grade(
        self,
        answer: dict[str, Any],
        question: dict[str, Any],
        approved_rubric: dict[str, Any],
        ocr_confidence: float | None = None,
    ) -> list[CriterionEvaluation]:
        """Grade one segmented student answer across every criterion of `question`."""
        if approved_rubric.get("status") != "approved":
            raise ValueError("Refusing to grade: rubric status must be 'approved'.")

        qid = str(question["question_id"])
        rubric_q = next(
            (q for q in approved_rubric.get("questions", []) if str(q["question_id"]) == qid),
            None,
        )
        if rubric_q is None:
            raise KeyError(f"Question '{qid}' not found in approved rubric.")

        ans_text = str(answer.get("answer_text") or "").strip()
        qtype = str(rubric_q.get("question_type", "theory"))
        img_path = answer.get("image_path")
        seg_uncertain = bool(answer.get("segmentation_uncertain", False))
        page_num = answer.get("page_number")

        evaluations: list[CriterionEvaluation] = []
        for crit in rubric_q.get("criteria", []):
            crit_id = str(crit["criterion_id"])
            crit_desc = str(crit["description"])
            max_m = float(crit["max_marks"])

            row_stub = {
                "question_text": rubric_q["question_text"],
                "rubric_criterion": crit_desc,
                "reference_answer": rubric_q.get("reference_answer", ""),
                "answer_text": ans_text or "[EMPTY ANSWER]",
            }
            text_a, text_b = format_prompt_pair(row_stub)
            if self.encoding_mode == "siamese":
                enc = self.tokenizer(
                    [text_b], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                )
                enc_ref = self.tokenizer(
                    [text_a], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                )
            else:
                enc = self.tokenizer(
                    [text_a], [text_b], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                )
                enc_ref = None
            images_t = None
            has_img_t = None
            if self.use_image:
                if img_path and Path(img_path).exists():
                    images_t = load_image_tensor(img_path).unsqueeze(0).to(self.device)
                    has_img_t = torch.tensor([True], dtype=torch.bool, device=self.device)
                else:
                    images_t = torch.zeros((1, 3, 224, 224), dtype=torch.float32, device=self.device)
                    has_img_t = torch.tensor([False], dtype=torch.bool, device=self.device)

            logits = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device),
                token_type_ids=enc["token_type_ids"].to(self.device) if "token_type_ids" in enc else None,
                images=images_t,
                has_image=has_img_t,
                ref_input_ids=enc_ref["input_ids"].to(self.device) if enc_ref is not None else None,
                ref_attention_mask=enc_ref["attention_mask"].to(self.device) if enc_ref is not None else None,
                ref_token_type_ids=enc_ref["token_type_ids"].to(self.device) if (enc_ref is not None and "token_type_ids" in enc_ref) else None,
            )

            if self.model.head_type == "ordinal":
                probs_np = apply_temperature(logits.cpu().numpy(), self.temperature)
                probs_t = torch.tensor(probs_np, dtype=torch.float32)
                pred_level = int(probs_np[0].argmax())
                conf = float(probs_np[0].max())
                ai_m = float(expected_marks(probs_t, torch.tensor([max_m])).item())
            else:
                frac = float(logits.clamp(0.0, 1.0).item())
                pred_level = int(round(frac * 4))
                conf = 0.5
                ai_m = round(frac * max_m, 2)

            if not ans_text:
                ai_m = 0.0
                pred_level = 0

            verifier_res = self._run_verifier(crit, ans_text) if ans_text else None
            math_parse_failed = bool(verifier_res and verifier_res.get("parsed") is False)
            verifier_eq = None
            if verifier_res is not None:
                if "equivalent" in verifier_res:
                    verifier_eq = verifier_res["equivalent"]
                elif "passed_count" in verifier_res and verifier_res.get("total_count", 0) > 0:
                    verifier_eq = verifier_res["passed_count"] == verifier_res["total_count"]

            triggers = evaluate_review_triggers(
                calibrated_confidence=conf,
                threshold=self.confidence_threshold,
                ocr_confidence=ocr_confidence,
                segmentation_uncertain=seg_uncertain,
                answer_type=qtype,
                diagram_supported=bool(img_path) and qtype == "diagram" and self.use_image,
                verifier_equivalent=verifier_eq,
                pred_score_frac=(ai_m / max_m) if max_m > 0 else 0.0,
                math_parse_failed=math_parse_failed,
            )

            rec_dict = {
                "rubric_criterion_id": crit_id,
                "rubric_criterion": crit_desc,
                "ai_marks": round(ai_m, 2),
                "max_marks": max_m,
                "score_level": pred_level,
                "confidence": conf,
                "page_number": page_num,
                "evidence_span": ans_text,
                "verifier_result": verifier_res,
                "review_reasons": triggers["reasons"],
            }
            justification = build_feedback(rec_dict)

            evaluations.append(
                CriterionEvaluation(
                    question_id=qid,
                    rubric_criterion_id=crit_id,
                    rubric_criterion=crit_desc,
                    max_marks=max_m,
                    ai_marks=round(ai_m, 2),
                    score_level=pred_level,
                    confidence=round(conf, 4),
                    review_required=triggers["review_required"],
                    review_reasons=triggers["reasons"],
                    evidence_span=ans_text,
                    page_number=page_num,
                    image_path=str(img_path) if img_path else None,
                    verifier_result=verifier_res,
                    justification=justification,
                    model_version=self.model_version,
                )
            )
        return evaluations
