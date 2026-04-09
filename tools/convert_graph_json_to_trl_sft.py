#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

SYSTEM_PROMPT_TEMPLATE = """You are an expert budget-aware parallel reasoning graph planner.

Your job is NOT to solve the original problem.
Your job is to analyze the problem under a {budget} compute budget and output exactly one valid JSON object describing the best reasoning graph.

Allowed modes:
- serial
- strategy
- decompose
- verify

Output JSON fields exactly:
- task_analysis
- selected_mode
- selected_width
- selection_rationale
- why_not_others
- branches
- merge_instruction

Rules:
1. Return only one valid JSON object and nothing else.
2. All fields must be written in English.
3. Do not solve the original problem.
4. If selected_mode is "serial", then selected_width must be 1 and there must be exactly one branch.
5. Each branch must be self-contained, non-redundant, and directly usable by a downstream solver.
6. The merge_instruction must explain how to combine branch outputs into a final solution path."""


def build_system_prompt(budget: str) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(budget=budget)

ALLOWED_MODES = {"serial", "strategy", "decompose", "verify"}
DEFAULT_TOKENIZER_PATH = "Qwen/Qwen3-4B"

LOGGER = logging.getLogger("convert_graph_json_to_trl_sft")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert graph-planner JSON/JSONL data into TRL SFT parquet files (conversational format)."
    )
    parser.add_argument("--input_path", required=True, help="Input file or directory containing JSON/JSONL files.")
    parser.add_argument("--output_dir", required=True, help="Directory to write train.parquet and val.parquet.")
    parser.add_argument("--val_ratio", type=float, default=0.02, help="Validation split ratio. Default: 0.02.")
    parser.add_argument("--max_length", type=int, default=3072, help="Skip samples longer than this token length.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic splitting.")
    parser.add_argument(
        "--tokenizer_path",
        default=DEFAULT_TOKENIZER_PATH,
        help=f"Path to tokenizer for length filtering. Default: {DEFAULT_TOKENIZER_PATH}",
    )
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def collect_input_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    files = [path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() in {".jsonl", ".json"}]
    return sorted(files)


def load_records_from_file(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8").lstrip("\ufeff")
    if not text.strip():
        return []

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None

    if payload is not None:
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            return [payload]
        raise ValueError(f"Top-level JSON must be an object or array in {path}")

    decoder = json.JSONDecoder()
    index = 0
    items: list[Any] = []
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        item, next_index = decoder.raw_decode(text, index)
        items.append(item)
        index = next_index
    return items


def infer_budget(path: Path) -> str | None:
    parent_hits = {part.lower() for part in path.parts[:-1] if part.lower() in {"high", "mid"}}
    if len(parent_hits) == 1:
        return next(iter(parent_hits))
    if len(parent_hits) > 1:
        return None

    file_hits = {name for name in ("high", "mid") if name in path.name.lower()}
    if len(file_hits) == 1:
        return next(iter(file_hits))
    return None


def validate_record(record: Any) -> str | None:
    if not isinstance(record, dict):
        return "record_is_not_object"

    original_problem = record.get("original_problem")
    if not isinstance(original_problem, str) or not original_problem.strip():
        return "original_problem_empty"

    graph = record.get("generated_graph")
    if not isinstance(graph, dict):
        return "generated_graph_missing"

    selected_mode = graph.get("selected_mode")
    if selected_mode not in ALLOWED_MODES:
        return "invalid_selected_mode"

    branches = graph.get("branches")
    if not isinstance(branches, list) or not branches:
        return "branches_empty"

    selected_width = graph.get("selected_width")
    if not isinstance(selected_width, int):
        return "selected_width_not_int"
    if selected_width != len(branches):
        return "selected_width_mismatch"
    if selected_mode == "serial" and selected_width != 1:
        return "serial_width_not_one"

    merge_instruction = graph.get("merge_instruction")
    if not isinstance(merge_instruction, str) or not merge_instruction.strip():
        return "merge_instruction_empty"

    return None


def build_user_prompt(original_problem: str, budget: str) -> str:
    return f"Domain: math\nBudget: {budget}\n\nProblem:\n{original_problem}"


def normalize_source_line_number(record: dict[str, Any], record_index: int) -> int:
    value = record.get("source_line_number")
    if isinstance(value, int):
        return value
    return record_index


def build_output_row(record: dict[str, Any], source_path: Path, record_index: int, budget: str) -> dict[str, Any]:
    graph = record["generated_graph"]
    assistant_json = json.dumps(graph, ensure_ascii=False)
    source_file = record.get("source_file")
    if not isinstance(source_file, str) or not source_file.strip():
        source_file = source_path.name

    return {
        "messages": [
            {"role": "system", "content": build_system_prompt(budget)},
            {"role": "user", "content": build_user_prompt(record["original_problem"], budget)},
            {"role": "assistant", "content": assistant_json},
        ],
        "selected_mode": graph["selected_mode"],
        "selected_width": graph["selected_width"],
        "source_line_number": normalize_source_line_number(record, record_index),
        "source_file": source_file,
    }


def load_tokenizer(tokenizer_path: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for token statistics and length filtering. "
            "Install it via: pip install transformers"
        ) from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load tokenizer from {tokenizer_path}: {exc}") from exc

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def count_message_tokens(tokenizer, messages: list[dict[str, str]]) -> int:
    result = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    # transformers >=5.x returns BatchEncoding; older versions return a plain list
    if hasattr(result, "input_ids"):
        ids = result["input_ids"]
        return len(ids) if isinstance(ids, list) else int(ids.shape[-1])
    if hasattr(result, "shape"):
        return int(result.shape[-1])
    return len(result)


def percentile(sorted_values: list[int], ratio: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * ratio
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    lower_value = sorted_values[lower]
    upper_value = sorted_values[upper]
    weight = position - lower
    return lower_value + (upper_value - lower_value) * weight


def summarize_token_lengths(lengths: list[int]) -> dict[str, float]:
    sorted_lengths = sorted(lengths)
    return {
        "p50": percentile(sorted_lengths, 0.50),
        "p90": percentile(sorted_lengths, 0.90),
        "p95": percentile(sorted_lengths, 0.95),
        "max": float(sorted_lengths[-1]),
    }


def stratified_split(rows: list[dict[str, Any]], val_ratio: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["selected_mode"]].append(row)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for mode in sorted(grouped):
        bucket = list(grouped[mode])
        rng.shuffle(bucket)
        count = len(bucket)
        if count < 2 or val_ratio <= 0:
            val_count = 0
        else:
            val_count = round(count * val_ratio)
            val_count = max(1, min(count - 1, val_count))

        val_rows.extend(bucket[:val_count])
        train_rows.extend(bucket[val_count:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def log_mode_counts(label: str, rows: list[dict[str, Any]]) -> None:
    counts = Counter(row["selected_mode"] for row in rows)
    LOGGER.info("%s mode counts: %s", label, dict(sorted(counts.items())))


def main() -> int:
    args = parse_args()
    setup_logging()

    input_path = Path(args.input_path).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    try:
        files = collect_input_files(input_path)
    except Exception as exc:
        LOGGER.error("Failed to collect input files: %s", exc)
        return 1

    if not files:
        LOGGER.error("No JSON/JSONL files found under %s", input_path)
        return 1

    LOGGER.info("Found %d input files", len(files))

    invalid_reasons: Counter[str] = Counter()
    file_parse_errors: Counter[str] = Counter()
    token_lengths: list[int] = []
    valid_rows: list[dict[str, Any]] = []
    total_records = 0
    filtered_over_max = 0

    try:
        tokenizer = load_tokenizer(args.tokenizer_path)
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1

    for path in files:
        try:
            records = load_records_from_file(path)
        except Exception as exc:
            LOGGER.exception("Failed to parse %s: %s", path, exc)
            file_parse_errors[str(path)] += 1
            continue

        if not records:
            LOGGER.warning("Skipping empty file: %s", path)
            continue

        budget = infer_budget(path)
        if budget is None:
            LOGGER.warning("Skipping %s because budget could not be inferred from path", path)
            file_parse_errors[f"{path}:ambiguous_budget"] += 1
            continue

        LOGGER.info("Processing %s with budget=%s (%d records)", path, budget, len(records))
        for record_index, record in enumerate(records, start=1):
            total_records += 1

            reason = validate_record(record)
            if reason is not None:
                invalid_reasons[reason] += 1
                LOGGER.warning(
                    "Skipping invalid sample: file=%s record_index=%d reason=%s",
                    path,
                    record_index,
                    reason,
                )
                continue

            row = build_output_row(record, path, record_index, budget)
            token_length = count_message_tokens(tokenizer, row["messages"])
            token_lengths.append(token_length)

            if token_length > args.max_length:
                filtered_over_max += 1
                LOGGER.warning(
                    "Skipping overlength sample: file=%s record_index=%d tokens=%d max_length=%d",
                    path,
                    record_index,
                    token_length,
                    args.max_length,
                )
                continue

            valid_rows.append(row)

    if token_lengths:
        stats = summarize_token_lengths(token_lengths)
        LOGGER.info(
            "Token length stats on valid-structure samples: p50=%.1f p90=%.1f p95=%.1f max=%.0f",
            stats["p50"],
            stats["p90"],
            stats["p95"],
            stats["max"],
        )
    else:
        LOGGER.warning("No samples reached tokenization.")

    if not valid_rows:
        LOGGER.error("No valid rows available after validation and length filtering.")
        LOGGER.info("Invalid reasons: %s", dict(sorted(invalid_reasons.items())))
        LOGGER.info("File parse errors: %s", dict(sorted(file_parse_errors.items())))
        return 1

    train_rows, val_rows = stratified_split(valid_rows, args.val_ratio, args.seed)
    if not train_rows:
        LOGGER.error("Train split is empty after stratified split.")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.parquet"
    val_path = output_dir / "val.parquet"

    pd.DataFrame(train_rows).to_parquet(train_path, index=False)
    pd.DataFrame(val_rows).to_parquet(val_path, index=False)

    LOGGER.info("Wrote train parquet: %s", train_path)
    LOGGER.info("Wrote val parquet: %s", val_path)
    LOGGER.info("Total scanned records: %d", total_records)
    LOGGER.info("Valid rows kept: %d", len(valid_rows))
    LOGGER.info("Invalid rows skipped: %d", sum(invalid_reasons.values()))
    LOGGER.info("Overlength rows skipped: %d", filtered_over_max)
    LOGGER.info("Train rows: %d", len(train_rows))
    LOGGER.info("Val rows: %d", len(val_rows))
    LOGGER.info("Invalid reasons: %s", dict(sorted(invalid_reasons.items())))
    LOGGER.info("File parse errors: %s", dict(sorted(file_parse_errors.items())))
    log_mode_counts("Kept", valid_rows)
    log_mode_counts("Train", train_rows)
    log_mode_counts("Val", val_rows)

    return 0


if __name__ == "__main__":
    sys.exit(main())
