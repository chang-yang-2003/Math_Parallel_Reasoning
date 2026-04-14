from __future__ import annotations

import argparse
import json
from typing import Any

import pandas as pd

from project.planner.planner_prompts import build_planner_messages
from project.utils.io_utils import read_jsonl
from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.data_tools.build_planner_rl_parquet")


def render_messages_fallback(messages: list[dict[str, str]]) -> str:
    chunks = []
    for message in messages:
        chunks.append(f"<|{message['role']}|>\n{message['content'].strip()}")
    chunks.append("<|assistant|>\n")
    return "\n\n".join(chunks)


def load_tokenizer(tokenizer_path: str | None) -> Any | None:
    if tokenizer_path is None:
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    try:
        return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    except Exception:
        return None


def maybe_render_with_tokenizer(messages: list[dict[str, str]], tokenizer: Any | None) -> str:
    if tokenizer is None:
        return render_messages_fallback(messages)
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return render_messages_fallback(messages)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a VeRL-ready planner RL parquet dataset.")
    parser.add_argument("--input_file", default="data/processed/planner_problems.jsonl")
    parser.add_argument("--output_file", default="data/processed/planner_rl.parquet")
    parser.add_argument("--tokenizer_path", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    rows = read_jsonl(args.input_file)
    tokenizer = load_tokenizer(args.tokenizer_path)
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        messages = build_planner_messages(row["original_problem"], budget=str(row.get("budget", "mid")))
        prompt_text = maybe_render_with_tokenizer(messages, tokenizer)
        extra_info = {
            "problem_id": row["problem_id"],
            "original_problem": row["original_problem"],
            "budget": row.get("budget", "mid"),
            "source_file": row.get("source_file"),
            "source_line_number": row.get("source_line_number"),
        }
        if row.get("hidden_rubric") is not None:
            extra_info["hidden_rubric"] = row["hidden_rubric"]
        for key in ("ground_truth", "expected_answer", "answer", "final_answer", "solution", "target_answer"):
            if key in row:
                extra_info["answer_key"] = row[key]
                break
        output_rows.append(
            {
                # Newer VeRL PPO expects raw chat messages in `prompt`,
                # plus structured `reward_model` / `extra_info` objects.
                "prompt": messages,
                "prompt_text": prompt_text,
                "messages": json.dumps(messages, ensure_ascii=False),
                "reward_model": {"ground_truth": "{}"},
                "ground_truth": "{}",
                "extra_info": extra_info,
                "data_source": "planner_rl",
            }
        )
    pd.DataFrame(output_rows).to_parquet(args.output_file, index=False)
    LOGGER.info("Wrote %d planner RL rows to %s", len(output_rows), args.output_file)


if __name__ == "__main__":
    main()
