from __future__ import annotations

import math
import re
from typing import Any


BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
MATH_DELIM_PATTERN = re.compile(r"^\$+|\$+$")


def extract_boxed_answer(text: str) -> str | None:
    match = BOXED_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return None


def strip_math_wrappers(text: str) -> str:
    cleaned = text.strip()
    cleaned = MATH_DELIM_PATTERN.sub("", cleaned)
    cleaned = cleaned.replace("\\left", "").replace("\\right", "")
    cleaned = cleaned.replace("\\,", "").replace("\\!", "")
    cleaned = cleaned.strip()
    return cleaned


def normalize_string_answer(value: Any) -> str:
    text = strip_math_wrappers(str(value))
    return re.sub(r"\s+", "", text).lower()


def _latex_to_plain(expr: str) -> str:
    text = strip_math_wrappers(expr)
    text = text.replace("\\cdot", "*").replace("\\times", "*")
    text = text.replace("\\pi", "pi")
    text = text.replace("^", "**")
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\dfrac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", text)
    text = text.replace("{", "(").replace("}", ")")
    return text


def _try_parse_sympy(expr: str):
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except Exception:  # pragma: no cover - optional dependency
        return None

    cleaned = strip_math_wrappers(expr)
    if not cleaned:
        return None

    parse_latex = None
    try:
        from sympy.parsing.latex import parse_latex as _parse_latex

        parse_latex = _parse_latex
    except Exception:  # pragma: no cover - optional dependency
        parse_latex = None

    if parse_latex is not None and ("\\" in cleaned or "{" in cleaned):
        try:
            return parse_latex(cleaned)
        except Exception:
            pass

    plain = _latex_to_plain(cleaned)
    try:
        transformations = standard_transformations + (implicit_multiplication_application, convert_xor)
        return parse_expr(plain, transformations=transformations, evaluate=True)
    except Exception:
        pass

    try:
        return sympy.sympify(plain)
    except Exception:  # pragma: no cover - optional dependency
        return None


def _symbolic_equal(lhs: str, rhs: str) -> bool | None:
    left_expr = _try_parse_sympy(lhs)
    right_expr = _try_parse_sympy(rhs)
    if left_expr is None or right_expr is None:
        return None
    try:
        import sympy

        if sympy.simplify(left_expr - right_expr) == 0:
            return True
        return False
    except Exception:  # pragma: no cover - optional dependency
        return None


def _numeric_equal(lhs: str, rhs: str, tol: float = 1e-8) -> bool | None:
    left_expr = _try_parse_sympy(lhs)
    right_expr = _try_parse_sympy(rhs)
    if left_expr is None or right_expr is None:
        return None
    try:
        left_value = complex(left_expr.evalf())
        right_value = complex(right_expr.evalf())
        if any(math.isnan(value.real) or math.isnan(value.imag) for value in (left_value, right_value)):
            return None
        return abs(left_value - right_value) <= tol
    except Exception:  # pragma: no cover - optional dependency
        return None


def compare_single_answer(prediction: str | None, answer_key: Any) -> tuple[float | None, str]:
    if answer_key is None:
        return None, "no_answer_key"
    if prediction is None:
        return 0.0, "missing_prediction"

    pred_text = str(prediction).strip()
    gold_text = str(answer_key).strip()
    symbolic = _symbolic_equal(pred_text, gold_text)
    if symbolic is True:
        return 1.0, "symbolic"
    if symbolic is False:
        numeric = _numeric_equal(pred_text, gold_text)
        if numeric is True:
            return 1.0, "numeric"
    else:
        numeric = _numeric_equal(pred_text, gold_text)
        if numeric is True:
            return 1.0, "numeric"

    if normalize_string_answer(pred_text) == normalize_string_answer(gold_text):
        return 1.0, "string"
    return 0.0, "mismatch"


def compare_answers(prediction_text: str | None, answer_key: Any) -> dict[str, Any]:
    extracted_prediction = extract_boxed_answer(prediction_text or "") or prediction_text
    candidates = answer_key if isinstance(answer_key, list) else [answer_key]
    best_method = "no_answer_key"
    best_score: float | None = None
    for candidate in candidates:
        score, method = compare_single_answer(extracted_prediction, candidate)
        if score is None:
            continue
        if best_score is None or score > best_score:
            best_score = score
            best_method = method
            if score >= 1.0:
                break
    return {
        "final_correct": best_score,
        "comparison_method": best_method,
        "extracted_answer": extract_boxed_answer(prediction_text or "") or extracted_prediction,
    }

