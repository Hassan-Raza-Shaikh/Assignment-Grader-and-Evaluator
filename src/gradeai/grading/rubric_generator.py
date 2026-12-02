"""Rubric drafting and JSON-schema validation (spec Modules A & B).

Outputs always conform to schemas/rubric.schema.json with status='draft' until the
instructor explicitly approves them. Optional LLM drafting uses .env settings and falls
back cleanly to deterministic template criteria when offline or unconfigured.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import jsonschema

from gradeai.utils.paths import ROOT

RUBRIC_SCHEMA_PATH = ROOT / "schemas" / "rubric.schema.json"


def validate_rubric(rubric: dict[str, Any]) -> None:
    """Validate `rubric` against schemas/rubric.schema.json."""
    schema = json.loads(RUBRIC_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=rubric, schema=schema)


def _template_criteria(question: dict[str, Any]) -> list[dict[str, Any]]:
    qtype = str(question.get("question_type", "theory"))
    max_m = float(question.get("max_marks", 5.0))
    if qtype == "math":
        method_m = round(max_m * 0.6, 2)
        ans_m = round(max_m - method_m, 2)
        return [
            {
                "criterion_id": "C1",
                "description": "Correct mathematical setup, formulas, and intermediate derivation steps.",
                "max_marks": method_m,
                "expected_concepts": ["Valid formula", "Logical step progression"],
                "partial_credit_rules": ["Award method marks even if an earlier arithmetic error carries forward."],
            },
            {
                "criterion_id": "C2",
                "description": "Final mathematical expression or numerical result.",
                "max_marks": ans_m,
                "expected_concepts": ["Equivalent final answer"],
            },
        ]
    if qtype == "code":
        func_m = round(max_m * 0.7, 2)
        style_m = round(max_m - func_m, 2)
        return [
            {
                "criterion_id": "C1",
                "description": "Functional correctness on instructor test cases.",
                "max_marks": func_m,
                "expected_concepts": ["Correct output on edge and standard inputs"],
            },
            {
                "criterion_id": "C2",
                "description": "Algorithmic approach, complexity, and code clarity.",
                "max_marks": style_m,
                "expected_concepts": ["Appropriate data structure / complexity"],
            },
        ]
    if qtype == "diagram":
        return [
            {
                "criterion_id": "C1",
                "description": "Required components, accurate labels, and structural connections/topology.",
                "max_marks": max_m,
                "expected_concepts": ["All labelled nodes/blocks", "Correct directional connections"],
            }
        ]
    return [
        {
            "criterion_id": "C1",
            "description": "Conceptual accuracy, key terminology, and completeness of explanation.",
            "max_marks": max_m,
            "expected_concepts": ["Core concept definition", "Accurate reasoning"],
            "partial_credit_rules": ["Award partial credit for valid core idea missing secondary details."],
        }
    ]


def _try_llm_draft(assignment_id: str, questions: list[dict[str, Any]]) -> dict[str, Any] | None:
    api_key = os.environ.get("GRADEAI_LLM_API_KEY", "").strip()
    model = os.environ.get("GRADEAI_LLM_MODEL", "").strip()
    if not api_key or not model:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        prompt = (
            "Draft a structured grading rubric JSON matching schemas/rubric.schema.json with "
            "status='draft' and generated_by='llm_draft' for these questions:\n"
            + json.dumps(questions, indent=2)
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            timeout=20,
        )
        raw = json.loads(resp.choices[0].message.content)
        raw["assignment_id"] = assignment_id
        raw["status"] = "draft"
        raw["generated_by"] = "llm_draft"
        validate_rubric(raw)
        return raw
    except Exception:
        return None


def draft_rubric(
    assignment_id: str,
    questions: list[dict[str, Any]],
    rubric_version: str = "v1",
    use_llm: bool = False,
) -> dict[str, Any]:
    """Build a draft rubric conforming to schemas/rubric.schema.json."""
    if use_llm:
        llm_rubric = _try_llm_draft(assignment_id, questions)
        if llm_rubric is not None:
            return llm_rubric

    rubric = {
        "assignment_id": assignment_id,
        "rubric_version": rubric_version,
        "status": "draft",
        "generated_by": "instructor",
        "questions": [
            {
                "question_id": str(q["question_id"]),
                "question_text": str(q["question_text"]),
                "question_type": str(q.get("question_type", "theory")),
                "max_marks": float(q.get("max_marks", 5.0)),
                "reference_answer": str(q.get("reference_answer", "")),
                "criteria": q.get("criteria") or _template_criteria(q),
            }
            for q in questions
        ],
    }
    validate_rubric(rubric)
    return rubric
