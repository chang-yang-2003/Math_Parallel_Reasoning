from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from project.utils.io_utils import collect_files, load_json_records, stable_problem_id, write_jsonl
from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.data_tools.normalize_planner_data")
ANSWER_KEYS = ["ground_truth", "expected_answer", "answer", "final_answer", "solution", "target_answer"]
SKIP_FILE_TOKENS = ("verifier", "bootstrap", "refresh", "pairwise")
SKIP_RECORD_KEYS = ("candidate_plan", "candidate_id", "dim_scores", "hack_flags", "scalar_target")
DEFAULT_EXCLUDED_DIRS = {"processed", "outputs", "checkpoints", "runtime", "logs"}


def should_skip_file(path: Path) -> bool:
    lowered = str(path).lower()
    return any(token in lowered for token in SKIP_FILE_TOKENS)


def should_skip_record(record: dict[str, Any]) -> bool:
    return any(key in record and record[key] is not None for key in SKIP_RECORD_KEYS)


def infer_budget(path: Path, record: dict[str, Any]) -> str:
    if record.get("budget") in {"mid", "high"}:
        return str(record["budget"])
    lowered_parts = {part.lower() for part in path.parts}
    if "high" in lowered_parts or "high" in path.name.lower():
        return "high"
    return "mid"


def extract_original_problem(record: dict[str, Any]) -> str | None:
    original_problem = record.get("original_problem")
    if isinstance(original_problem, str) and original_problem.strip():
        return original_problem.strip()

    prompt = record.get("prompt")
    if isinstance(prompt, list):
        for message in prompt:
            if not isinstance(message, dict):
                continue
            if str(message.get("role", "")).lower() != "user":
                continue
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


def extract_problem_id(record: dict[str, Any], source_path: Path, record_index: int, original_problem: str) -> str:
    if record.get("problem_id"):
        return str(record["problem_id"])

    extra_info = record.get("extra_info")
    if isinstance(extra_info, dict):
        for key in ("problem_id", "index", "sample_id", "id"):
            if extra_info.get(key) is not None:
                return f"{source_path.stem}_{extra_info[key]}"

    line_number = record.get("source_line_number") or record_index
    return f"{source_path.stem}_{line_number}_{stable_problem_id(original_problem, prefix='planner')}"


def extract_answer_key(record: dict[str, Any]) -> tuple[str | None, Any]:
    for key in ANSWER_KEYS:
        if key in record and record[key] is not None:
            return key, record[key]
    reward_model = record.get("reward_model")
    if isinstance(reward_model, dict) and reward_model.get("ground_truth") is not None:
        return "ground_truth", reward_model["ground_truth"]
    return None, None


def normalize_record(record: dict[str, Any], source_path: Path, record_index: int) -> dict[str, Any] | None:
    if should_skip_record(record):
        return None

    original_problem = extract_original_problem(record)
    if original_problem is None:
        return None

    problem_id = extract_problem_id(record, source_path, record_index, original_problem)
    row: dict[str, Any] = {
        "problem_id": str(problem_id),
        "original_problem": original_problem,
        "budget": infer_budget(source_path, record),
        "source_file": str(source_path),
        "source_line_number": int(record.get("source_line_number") or record_index),
    }

    if isinstance(record.get("hidden_rubric"), dict):
        row["hidden_rubric"] = record["hidden_rubric"]

    answer_key_name, answer_value = extract_answer_key(record)
    if answer_key_name is not None:
        row[answer_key_name] = answer_value

    extra_info = record.get("extra_info")
    if isinstance(extra_info, dict):
        row["extra_info"] = extra_info

    data_source = record.get("data_source")
    if data_source is not None:
        row["data_source"] = data_source

    return row


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize planner RL problems into a canonical JSONL file.")
    parser.add_argument("--input_roots", default="RL_data/train_filtered_level6.jsonl")
    parser.add_argument("--output_file", default="data/processed/planner_problems.jsonl")
    parser.add_argument("--excluded_dirs", default="processed,outputs,checkpoints,runtime,logs")
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    roots = [item.strip() for item in args.input_roots.split(",") if item.strip()]
    excluded_dirs = {item.strip() for item in args.excluded_dirs.split(",") if item.strip()} or DEFAULT_EXCLUDED_DIRS
    files = [
        path
        for path in collect_files(roots)
        if not any(part in excluded_dirs for part in path.parts) and not should_skip_file(path)
    ]

    rows: list[dict[str, Any]] = []
    seen_problem_ids: set[str] = set()
    for path in files:
        for record_index, raw_record in enumerate(load_json_records(path), start=1):
            if not isinstance(raw_record, dict):
                continue
            row = normalize_record(raw_record, path, record_index)
            if row is None:
                continue
            if row["problem_id"] in seen_problem_ids:
                continue
            seen_problem_ids.add(row["problem_id"])
            rows.append(row)

    write_jsonl(args.output_file, rows)
    LOGGER.info("Wrote %d normalized planner rows to %s", len(rows), args.output_file)


if __name__ == "__main__":
    main()
