#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_TOKENIZER_PATH = "Qwen/Qwen3-4B"
LOGGER = logging.getLogger("inspect_sft_batch")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a few samples from a VeRL SFT parquet file.")
    parser.add_argument("--parquet_path", required=True, help="Path to train.parquet or val.parquet.")
    parser.add_argument("--num_samples", type=int, default=3, help="Number of random rows to inspect.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic sampling.")
    parser.add_argument(
        "--tokenizer_path",
        default=DEFAULT_TOKENIZER_PATH,
        help=f"Tokenizer path. Default: {DEFAULT_TOKENIZER_PATH}",
    )
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def load_tokenizer(tokenizer_path: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for token inspection. Run this script inside your VeRL Docker environment."
        ) from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load tokenizer from {tokenizer_path}: {exc}") from exc

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def normalize_nested(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: normalize_nested(child) for key, child in value.items()}
    if isinstance(value, list):
        return [normalize_nested(child) for child in value]
    if hasattr(value, "tolist") and not isinstance(value, str):
        return normalize_nested(value.tolist())
    return value


def count_message_tokens(tokenizer, messages: list[dict[str, str]]) -> int:
    result = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    # transformers >=5.x returns BatchEncoding; older versions return a plain list
    if hasattr(result, "input_ids"):
        ids = result["input_ids"]
        return len(ids) if isinstance(ids, list) else int(ids.shape[-1])
    if hasattr(result, "shape"):
        return int(result.shape[-1])
    return len(result)


def find_last_assistant_content(messages: list[dict[str, Any]]) -> str | None:
    for message in reversed(messages):
        if message.get("role") == "assistant":
            content = message.get("content")
            if isinstance(content, str):
                return content
    return None


def main() -> int:
    args = parse_args()
    setup_logging()

    parquet_path = Path(args.parquet_path).expanduser().resolve()
    if not parquet_path.exists():
        LOGGER.error("Parquet file does not exist: %s", parquet_path)
        return 1

    try:
        tokenizer = load_tokenizer(args.tokenizer_path)
    except Exception as exc:
        LOGGER.error("%s", exc)
        return 1

    try:
        dataframe = pd.read_parquet(parquet_path)
    except Exception as exc:
        LOGGER.error("Failed to read parquet %s: %s", parquet_path, exc)
        return 1

    if dataframe.empty:
        LOGGER.error("Parquet file is empty: %s", parquet_path)
        return 1

    sample_count = min(args.num_samples, len(dataframe))
    rng = random.Random(args.seed)
    row_indices = list(range(len(dataframe)))
    sampled_indices = sorted(rng.sample(row_indices, sample_count))

    json_failures = 0
    mode_mismatches = 0

    for display_index, row_index in enumerate(sampled_indices, start=1):
        row = dataframe.iloc[row_index].to_dict()
        messages = normalize_nested(row.get("messages"))
        if not isinstance(messages, list):
            LOGGER.error("Row %d has invalid messages payload: %r", row_index, type(messages).__name__)
            json_failures += 1
            continue

        token_length = count_message_tokens(tokenizer, messages)
        assistant_content = find_last_assistant_content(messages)
        parsed_assistant = None
        json_ok = False
        assistant_selected_mode = None

        if assistant_content is not None:
            try:
                parsed_assistant = json.loads(assistant_content)
                json_ok = isinstance(parsed_assistant, dict)
                if json_ok:
                    assistant_selected_mode = parsed_assistant.get("selected_mode")
                else:
                    json_failures += 1
            except json.JSONDecodeError:
                json_failures += 1
        else:
            json_failures += 1

        row_selected_mode = row.get("selected_mode")
        mode_match = json_ok and row_selected_mode == assistant_selected_mode
        if json_ok and row_selected_mode != assistant_selected_mode:
            mode_mismatches += 1

        print("=" * 100)
        print(f"Sample {display_index}/{sample_count} | row_index={row_index} | token_length={token_length}")
        print(
            f"source_file={row.get('source_file')} | source_line_number={row.get('source_line_number')} "
            f"| selected_mode={row_selected_mode}"
        )
        print(f"assistant_json_valid={json_ok} | assistant_selected_mode={assistant_selected_mode} | mode_match={mode_match}")
        print("-" * 100)
        for message_index, message in enumerate(messages, start=1):
            print(f"[{message_index}] role={message.get('role')}")
            print(message.get("content", ""))
            print("-" * 100)

    print("=" * 100)
    print(f"Summary for {parquet_path}")
    print(f"sampled_rows={sample_count}")
    print(f"assistant_json_failures={json_failures}")
    print(f"selected_mode_mismatches={mode_mismatches}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
