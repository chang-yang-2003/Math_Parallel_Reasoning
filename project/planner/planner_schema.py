from __future__ import annotations

import argparse
import json
from typing import Any

from project.utils.json_utils import safe_json_loads, to_pretty_json


ALLOWED_MODES = ["serial", "strategy", "decompose", "verify"]
REQUIRED_FIELDS = [
    "task_analysis",
    "selected_mode",
    "selected_width",
    "selection_rationale",
    "why_not_others",
    "branches",
    "merge_instruction",
]


def parse_planner_json(text_or_obj: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(text_or_obj, dict):
        return text_or_obj
    payload = safe_json_loads(text_or_obj, default=None)
    if not isinstance(payload, dict):
        raise ValueError("Planner output is not a valid JSON object.")
    return payload


def validate_why_not_others(selected_mode: str, why_not_others: Any) -> list[str]:
    errors: list[str] = []
    expected_other_modes = {mode for mode in ALLOWED_MODES if mode != selected_mode}
    if not isinstance(why_not_others, list):
        return ["why_not_others must be a list."]
    covered_modes = set()
    for item in why_not_others:
        if not isinstance(item, dict):
            errors.append("why_not_others entries must be objects.")
            continue
        mode = item.get("mode")
        reason = item.get("reason")
        if mode in expected_other_modes and isinstance(reason, str) and reason.strip():
            covered_modes.add(mode)
        else:
            errors.append(f"Invalid why_not_others entry: {item!r}")
    missing = sorted(expected_other_modes - covered_modes)
    if missing:
        errors.append(f"why_not_others does not cover all alternative modes: {missing}")
    return errors


def validate_planner_payload(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in payload:
            errors.append(f"Missing required field: {field}")

    selected_mode = payload.get("selected_mode")
    if selected_mode not in ALLOWED_MODES:
        errors.append(f"selected_mode must be one of {ALLOWED_MODES}")

    branches = payload.get("branches")
    if not isinstance(branches, list) or not branches:
        errors.append("branches must be a non-empty list")
    else:
        for index, branch in enumerate(branches, start=1):
            if not isinstance(branch, dict):
                errors.append(f"branches[{index}] must be an object")
                continue
            for key in ("id", "role", "goal", "input_text"):
                if key not in branch:
                    errors.append(f"branches[{index}] missing field: {key}")

    selected_width = payload.get("selected_width")
    if not isinstance(selected_width, int):
        errors.append("selected_width must be an integer")
    elif isinstance(branches, list) and selected_width != len(branches):
        errors.append("selected_width must equal len(branches)")

    if selected_mode == "serial" and selected_width != 1:
        errors.append("serial mode requires selected_width == 1")

    merge_instruction = payload.get("merge_instruction")
    if not isinstance(merge_instruction, str) or not merge_instruction.strip():
        errors.append("merge_instruction must be a non-empty string")

    if isinstance(selected_mode, str):
        errors.extend(validate_why_not_others(selected_mode, payload.get("why_not_others")))
    return errors


def pretty_print_planner(payload: dict[str, Any]) -> str:
    return to_pretty_json(payload)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a planner JSON payload.")
    parser.add_argument("--text", default=None)
    parser.add_argument("--file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if bool(args.text) == bool(args.file):
        raise SystemExit("Provide exactly one of --text or --file.")
    raw = args.text if args.text is not None else open(args.file, "r", encoding="utf-8").read()
    payload = parse_planner_json(raw)
    errors = validate_planner_payload(payload)
    print(json.dumps({"valid": not errors, "errors": errors, "payload": payload}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

