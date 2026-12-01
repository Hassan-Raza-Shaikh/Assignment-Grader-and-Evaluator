"""Hybrid grading engine (spec Module E).

grade(answer, question, approved_rubric) -> list[CriterionEvaluation]
For each criterion: run the trained GraderModel, attach verifier evidence (maths/code) if the criterion
has a verifier, apply calibrated confidence, then review_policy decides accept vs review.
Refuses to run if the rubric status is not 'approved'.
The LLM never sets marks here.

TODO (Phase 6).
"""
