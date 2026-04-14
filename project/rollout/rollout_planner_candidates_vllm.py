from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from project.planner.planner_prompts import build_planner_messages
from project.utils.io_utils import openai_chat_completion, read_jsonl, write_jsonl
from project.utils.json_utils import safe_json_loads
from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.rollout.rollout_planner_candidates_vllm")


def rollout_one(row: dict[str, Any], api_base: str, model_name: str, num_candidates: int, max_tokens: int, temperature: float, top_p: float) -> list[dict[str, Any]]:
    response = openai_chat_completion(
        api_base=api_base,
        model=model_name,
        messages=build_planner_messages(row["original_problem"], budget=row.get("budget", "mid")),
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        n=num_candidates,
    )
    outputs: list[dict[str, Any]] = []
    for sample_index, choice in enumerate(response.get("choices", []), start=1):
        text = choice["message"]["content"]
        parsed = safe_json_loads(text, default=None)
        outputs.append(
            {
                "problem_id": row["problem_id"],
                "candidate_id": f"{row['problem_id']}__refresh_{sample_index}",
                "original_problem": row["original_problem"],
                "budget": row.get("budget", "mid"),
                "planner_raw_text": text,
                "planner_graph": parsed if isinstance(parsed, dict) else None,
                "answer_key": row.get("ground_truth") or row.get("expected_answer") or row.get("answer") or row.get("final_answer") or row.get("solution") or row.get("target_answer"),
            }
        )
    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Roll out planner candidates from a vLLM planner service.")
    parser.add_argument("--input_file", default="data/processed/planner_problems.jsonl")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--api_base", default="http://127.0.0.1:8100/v1")
    parser.add_argument("--served_model_name", default="planner")
    parser.add_argument("--num_candidates", type=int, default=4)
    parser.add_argument("--num_problems", type=int, default=256)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    rows = read_jsonl(args.input_file)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    selected_rows = rows[: min(args.num_problems, len(rows))]
    all_outputs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for outputs in executor.map(
            lambda row: rollout_one(row, args.api_base, args.served_model_name, args.num_candidates, args.max_tokens, args.temperature, args.top_p),
            selected_rows,
        ):
            all_outputs.extend(outputs)
    write_jsonl(args.output_file, all_outputs)
    LOGGER.info("Wrote %d planner refresh candidates to %s", len(all_outputs), args.output_file)


if __name__ == "__main__":
    main()

