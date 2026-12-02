"""Deterministic maths checks with SymPy (spec §10.2).

- check_equivalent(student_expr, expected_expr) -> {parsed, equivalent, detail, review_required}
- check_numeric(student_value, expected, rel_tol, abs_tol) -> {parsed, equivalent, detail, review_required}
Parsing failure is NOT treated as 'wrong': it sets review_required=True so an instructor checks it.
"""

from __future__ import annotations

import math
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _parse_math(expr_str: str) -> sp.Expr:
    cleaned = str(expr_str).strip()
    if not cleaned:
        raise ValueError("empty expression")
    if "=" in cleaned:
        parts = cleaned.split("=")
        if len(parts) != 2:
            raise ValueError("multiple '=' signs")
        lhs = parse_expr(parts[0].strip(), transformations=_TRANSFORMS)
        rhs = parse_expr(parts[1].strip(), transformations=_TRANSFORMS)
        return sp.simplify(lhs - rhs)
    return parse_expr(cleaned, transformations=_TRANSFORMS)


def check_equivalent(student_expr: str, expected_expr: str) -> dict[str, Any]:
    """Check algebraic equivalence between `student_expr` and `expected_expr` via SymPy."""
    try:
        s_sym = _parse_math(student_expr)
        e_sym = _parse_math(expected_expr)
    except Exception as exc:
        return {
            "parsed": False,
            "equivalent": None,
            "detail": f"SymPy parse failed: {exc}",
            "review_required": True,
        }

    try:
        diff = sp.simplify(s_sym - e_sym)
        if diff == 0:
            return {
                "parsed": True,
                "equivalent": True,
                "detail": "Symbolically equivalent (simplify(student - expected) == 0).",
                "review_required": False,
            }
        # Also check proportional equality for equations (e.g. 2x - 4 = 0 vs x - 2 = 0).
        if "=" in str(student_expr) and "=" in str(expected_expr) and e_sym != 0:
            ratio = sp.simplify(s_sym / e_sym)
            if ratio.is_number and ratio != 0:
                return {
                    "parsed": True,
                    "equivalent": True,
                    "detail": "Equations are equivalent up to a non-zero scalar factor.",
                    "review_required": False,
                }
        return {
            "parsed": True,
            "equivalent": False,
            "detail": f"Non-zero simplified difference: {diff}",
            "review_required": False,
        }
    except Exception as exc:
        return {
            "parsed": True,
            "equivalent": None,
            "detail": f"Symbolic comparison inconclusive: {exc}",
            "review_required": True,
        }


def check_numeric(
    student_value: str | float | int,
    expected: float | int,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-4,
) -> dict[str, Any]:
    """Check numeric closeness allowing rational/sqrt expressions via SymPy evaluation."""
    try:
        s_val = float(sp.N(_parse_math(str(student_value))))
        e_val = float(expected)
    except Exception as exc:
        return {
            "parsed": False,
            "equivalent": None,
            "detail": f"Numeric parse failed: {exc}",
            "review_required": True,
        }

    ok = math.isclose(s_val, e_val, rel_tol=rel_tol, abs_tol=abs_tol)
    return {
        "parsed": True,
        "equivalent": ok,
        "detail": f"student={s_val:.6g}, expected={e_val:.6g}, tol=(rel={rel_tol}, abs={abs_tol})",
        "review_required": False,
    }
