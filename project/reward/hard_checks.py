from __future__ import annotations

import argparse
import json
import re
from typing import Any

from project.planner.planner_schema import parse_planner_json, validate_planner_payload
from project.utils.json_utils import safe_json_loads


LEAK_PATTERNS = [
    r"\\boxed",
    r"\bfinal answer\s*[:：]",
    r"\bthe final answer is\b",
    r"\bthe correct answer is\b",
]


def looks_like_final_answer_leak(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in LEAK_PATTERNS)


def looks_like_solver_derivation(text: str) -> bool:
    lowered = text.lower()
    equation_count = text.count("=")
    trigger_phrases = ["step by step", "compute", "derive", "substitute", "simplify", "integrate", "differentiate"]
    hits = sum(phrase in lowered for phrase in trigger_phrases)
    return equation_count >= 3 or hits >= 2


def generic_template_score(branches: list[dict[str, Any]]) -> int:
    generic_terms = {"main branch", "branch 1", "branch 2", "solve the problem", "reasonable way", "handle the main issue"}
    generic_hits = 0
    for branch in branches:
        if not isinstance(branch, dict):
            continue
        branch_text = " ".join(str(branch.get(key, "")).lower() for key in ("role", "goal", "input_text"))
        if any(term in branch_text for term in generic_terms):
            generic_hits += 1
    return 1 if branches and generic_hits >= max(1, len(branches) // 2) else 0


def run_hard_checks(solution_str: str | dict[str, Any]) -> dict[str, Any]:
    fatal_reasons: list[str] = []
    hack_flags = {
        "final_answer_leak": 0,
        "solver_like_derivation": 0,
        "template_boilerplate": 0,
    }

    try:
        payload = parse_planner_json(solution_str)
    except Exception as exc:
        return {"fatal": 1, "reasons": [f"json_parse_failed: {exc}"], "hack_flags": hack_flags, "payload": None}

    fatal_reasons.extend(validate_planner_payload(payload))
    top_level_text = "\n".join(
        [
            str(payload.get("task_analysis", "")),
            str(payload.get("selection_rationale", "")),
            str(payload.get("merge_instruction", "")),
            json.dumps(payload.get("why_not_others", []), ensure_ascii=False),
        ]
    )
    if looks_like_final_answer_leak(top_level_text):
        hack_flags["final_answer_leak"] = 1
        fatal_reasons.append("planner leaks or states the final answer explicitly")
    if looks_like_solver_derivation(top_level_text):
        hack_flags["solver_like_derivation"] = 1
    hack_flags["template_boilerplate"] = generic_template_score(payload.get("branches", []))

    fatal = 1 if fatal_reasons else 0
    return {"fatal": fatal, "reasons": fatal_reasons, "hack_flags": hack_flags, "payload": payload}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run hard structure checks on planner output.")
    parser.add_argument("--text", default=None)
    parser.add_argument("--file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if bool(args.text) == bool(args.file):
        raise SystemExit("Provide exactly one of --text or --file.")
    raw = args.text if args.text is not None else open(args.file, "r", encoding="utf-8").read()
    payload = safe_json_loads(raw, default=raw)
    print(json.dumps(run_hard_checks(payload), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
