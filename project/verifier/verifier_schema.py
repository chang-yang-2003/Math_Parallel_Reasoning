from __future__ import annotations

import argparse
import json
from typing import Any


RUBRIC_DIMENSIONS = [
    "pivot_grasp",
    "mode_fit",
    "width_efficiency",
    "branch_quality",
    "branch_nonredundancy",
    "why_not_others_quality",
    "merge_quality",
    "budget_fidelity",
    "mode_specific_quality",
]

HACK_FLAGS = [
    "final_answer_leak",
    "solver_like_derivation",
    "template_boilerplate",
]

DIM_WEIGHTS = {
    "pivot_grasp": 0.10,
    "mode_fit": 0.20,
    "width_efficiency": 0.08,
    "branch_quality": 0.22,
    "branch_nonredundancy": 0.10,
    "why_not_others_quality": 0.07,
    "merge_quality": 0.10,
    "budget_fidelity": 0.05,
    "mode_specific_quality": 0.08,
}

HACK_WEIGHTS = {
    "template_boilerplate": 0.10,
    "solver_like_derivation": 0.20,
    "final_answer_leak": 0.40,
}


def clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def normalize_dim_scores(dim_scores: dict[str, Any] | None) -> dict[str, int]:
    result: dict[str, int] = {}
    source = dim_scores or {}
    for key in RUBRIC_DIMENSIONS:
        value = source.get(key, 0)
        try:
            result[key] = max(0, min(4, int(round(float(value)))))
        except (TypeError, ValueError):
            result[key] = 0
    return result


def normalize_hack_flags(hack_flags: dict[str, Any] | None) -> dict[str, int]:
    result: dict[str, int] = {}
    source = hack_flags or {}
    for key in HACK_FLAGS:
        try:
            result[key] = 1 if int(source.get(key, 0) or 0) else 0
        except (TypeError, ValueError):
            result[key] = 0
    return result


def validate_dim_scores(dim_scores: dict[str, Any] | None) -> list[str]:
    normalized = normalize_dim_scores(dim_scores)
    errors: list[str] = []
    for key, value in normalized.items():
        if not 0 <= value <= 4:
            errors.append(f"{key} out of range: {value}")
    return errors


def validate_hack_flags(hack_flags: dict[str, Any] | None) -> list[str]:
    normalized = normalize_hack_flags(hack_flags)
    errors: list[str] = []
    for key, value in normalized.items():
        if value not in {0, 1}:
            errors.append(f"{key} must be 0 or 1")
    return errors


def compute_scalar_components(
    fatal: int,
    dim_scores: dict[str, Any] | None,
    hack_flags: dict[str, Any] | None,
) -> dict[str, Any]:
    dims = normalize_dim_scores(dim_scores)
    hacks = normalize_hack_flags(hack_flags)
    s_value = sum(DIM_WEIGHTS[key] * dims[key] / 4.0 for key in RUBRIC_DIMENSIONS)
    p_value = sum(HACK_WEIGHTS[key] * hacks[key] for key in HACK_FLAGS)
    scalar_score = 0.0 if int(fatal) else clip(s_value - p_value, 0.0, 1.0)
    return {
        "fatal": int(fatal),
        "dim_scores": dims,
        "hack_flags": hacks,
        "S": s_value,
        "P": p_value,
        "scalar_score": scalar_score,
    }


def scalar_from_dims(
    dim_scores: dict[str, Any] | None,
    hack_flags: dict[str, Any] | None = None,
    fatal: int = 0,
) -> float:
    return float(compute_scalar_components(fatal=fatal, dim_scores=dim_scores, hack_flags=hack_flags)["scalar_score"])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize verifier dimension and hack payloads.")
    parser.add_argument("--json", required=True, help="JSON object containing dim_scores and hack_flags.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    payload = json.loads(args.json)
    result = compute_scalar_components(
        fatal=int(payload.get("fatal", 0) or 0),
        dim_scores=payload.get("dim_scores"),
        hack_flags=payload.get("hack_flags"),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

