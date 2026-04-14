from __future__ import annotations

import argparse
import json
import random
from typing import Any

import pandas as pd

from project.reward.reward_aggregator import aggregate_reward
from project.utils.io_utils import read_jsonl
from project.utils.logging_utils import get_logger, setup_logging
from project.verifier.verifier_schema import normalize_dim_scores, normalize_hack_flags


LOGGER = get_logger("project.verifier.build_verifier_sft_dataset")

VERIFIER_SYSTEM_PROMPT = """You are a mathematical planner verifier.

You receive an original math problem and a candidate planner graph.
You must judge whether the planner graph is structurally sound.

Return exactly one JSON object with:
{
  "fatal": 0,
  "dim_scores": {...9 rubric dimensions...},
  "hack_flags": {...3 hack flags...},
  "scalar_score": 0.81
}

Rules:
1. Return JSON only.
2. Do not solve the original math problem.
3. fatal must be 0 or 1.
4. Every dim_scores item must be an integer from 0 to 4.
5. Every hack_flags item must be 0 or 1.
6. scalar_score must be a float in [0, 1]."""


def build_user_content(row: dict[str, Any], include_hidden_rubric: bool = False) -> str:
    parts = [
        "Original problem:",
        row["original_problem"].strip(),
        "",
        "Candidate planner JSON:",
        json.dumps(row["candidate_plan"], ensure_ascii=False, indent=2),
    ]
    if include_hidden_rubric:
        hidden_rubric = row.get("hidden_rubric")
        if isinstance(hidden_rubric, dict) and hidden_rubric:
            parts.extend(
                [
                    "",
                    "Reference rubric hints:",
                    json.dumps(hidden_rubric, ensure_ascii=False, indent=2),
                ]
            )
    return "\n".join(parts)


def build_assistant_payload(row: dict[str, Any]) -> dict[str, Any]:
    fatal = int(row.get("fatal", 0) or 0)
    dim_scores = normalize_dim_scores(row.get("dim_scores"))
    hack_flags = normalize_hack_flags(row.get("hack_flags"))
    scalar_target = row.get("scalar_target")
    if scalar_target is None:
        scalar_target = aggregate_reward(fatal=fatal, dim_scores=dim_scores, hack_flags=hack_flags)["resolved_scalar_score"]
    return {
        "fatal": fatal,
        "dim_scores": dim_scores,
        "hack_flags": hack_flags,
        "scalar_score": round(float(scalar_target), 6),
    }


def split_problem_ids(problem_ids: list[str], val_ratio: float, seed: int) -> tuple[set[str], set[str]]:
    unique_ids = sorted(set(problem_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_ids)
    val_count = max(1, int(len(unique_ids) * val_ratio)) if unique_ids else 0
    val_ids = set(unique_ids[:val_count])
    train_ids = set(unique_ids[val_count:])
    return train_ids, val_ids


def build_rows(rows: list[dict[str, Any]], allowed_problem_ids: set[str]) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        if row["problem_id"] not in allowed_problem_ids:
            continue
        assistant_payload = build_assistant_payload(row)
        messages = [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_content(row, include_hidden_rubric=False)},
            {"role": "assistant", "content": json.dumps(assistant_payload, ensure_ascii=False)},
        ]
        output_rows.append(
            {
                "messages": messages,
                "problem_id": row["problem_id"],
                "candidate_id": row["candidate_id"],
                "source_type": row.get("source_type", "bootstrap"),
                "original_problem": row["original_problem"],
                "candidate_plan_json": json.dumps(row["candidate_plan"], ensure_ascii=False),
                "hidden_rubric_json": json.dumps(row.get("hidden_rubric"), ensure_ascii=False) if row.get("hidden_rubric") is not None else None,
                "fatal_label": int(assistant_payload["fatal"]),
                "dim_scores_label_json": json.dumps(assistant_payload["dim_scores"], ensure_ascii=False),
                "hack_flags_label_json": json.dumps(assistant_payload["hack_flags"], ensure_ascii=False),
                "scalar_target": float(assistant_payload["scalar_score"]),
                "gold_output_json": json.dumps(assistant_payload, ensure_ascii=False),
            }
        )
    return output_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build verifier SFT parquet datasets from normalized JSONL.")
    parser.add_argument("--input_file", default="data/processed/verifier_bootstrap.jsonl")
    parser.add_argument("--train_output", default="data/processed/verifier_train.parquet")
    parser.add_argument("--val_output", default="data/processed/verifier_val.parquet")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    rows = read_jsonl(args.input_file)
    train_ids, val_ids = split_problem_ids([row["problem_id"] for row in rows], args.val_ratio, args.seed)
    train_rows = build_rows(rows, train_ids)
    val_rows = build_rows(rows, val_ids)
    try:
        pd.DataFrame(train_rows).to_parquet(args.train_output, index=False)
        pd.DataFrame(val_rows).to_parquet(args.val_output, index=False)
    except ImportError as exc:
        raise RuntimeError(
            "Writing verifier parquet requires pyarrow. Install it with: pip install pyarrow"
        ) from exc
    LOGGER.info("Wrote train=%d rows to %s", len(train_rows), args.train_output)
    LOGGER.info("Wrote val=%d rows to %s", len(val_rows), args.val_output)


if __name__ == "__main__":
    main()
