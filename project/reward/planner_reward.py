from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

from project.reward.hard_checks import run_hard_checks
from project.reward.reward_aggregator import aggregate_reward
from project.utils.io_utils import openai_chat_completion
from project.utils.logging_utils import get_logger, setup_logging
from project.verifier.build_verifier_sft_dataset import VERIFIER_SYSTEM_PROMPT, build_user_content


LOGGER = get_logger("project.reward.planner_reward")
ONLINE_SCALAR_SOURCE = "generated_scalar_score"


def call_verifier_service(candidate_plan: dict[str, Any], extra_info: dict[str, Any], retries: int = 3, retry_sleep_s: float = 3.0) -> dict[str, Any]:
    api_base = extra_info.get("verifier_api_base") or os.environ.get("VERIFIER_API_BASE", "http://127.0.0.1:8101/v1")
    model_name = extra_info.get("verifier_model_name") or os.environ.get("VERIFIER_MODEL_NAME", "verifier")
    record = {
        "original_problem": extra_info.get("original_problem", ""),
        "candidate_plan": candidate_plan,
    }
    messages = [
        {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(record, include_hidden_rubric=False)},
    ]
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = openai_chat_completion(
                api_base=api_base,
                model=model_name,
                messages=messages,
                temperature=0.0,
                max_tokens=int(extra_info.get("verifier_max_tokens", 8192)),
                top_p=1.0,
                timeout=int(extra_info.get("verifier_timeout", 120)),
            )
            text = response["choices"][0]["message"]["content"]
            payload = json.loads(text[text.index("{") : text.rindex("}") + 1])
            return payload
        except Exception as exc:  # pragma: no cover - service/runtime dependent
            last_error = exc
            LOGGER.warning("Verifier call failed on attempt %d/%d: %s", attempt, retries, exc)
            time.sleep(retry_sleep_s)
    raise RuntimeError(f"Verifier service unavailable after retries: {last_error}")


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    setup_logging(force=False)
    extra_info = extra_info or {}
    if isinstance(extra_info, str):
        try:
            extra_info = json.loads(extra_info)
        except json.JSONDecodeError:
            extra_info = {"extra_info_raw": extra_info}

    try:
        hard_check = run_hard_checks(solution_str)
        if hard_check["fatal"]:
            LOGGER.info("Planner reward hard fail: reasons=%s", hard_check["reasons"])
            return -1.0

        verifier_payload = call_verifier_service(hard_check["payload"], extra_info)
        merged_hacks = dict(verifier_payload.get("hack_flags", {}))
        for key, value in hard_check.get("hack_flags", {}).items():
            merged_hacks[key] = max(int(merged_hacks.get(key, 0) or 0), int(value or 0))
        reward_detail = aggregate_reward(
            int(verifier_payload.get("fatal", 0) or 0),
            verifier_payload.get("dim_scores", {}),
            merged_hacks,
            scalar_score=verifier_payload.get("scalar_score"),
        )
        LOGGER.info(
            "Reward debug | data_source=%s | scalar_source=%s | reward=%.4f | scalar=%.4f | agg_scalar=%.4f | S=%.4f | P=%.4f",
            data_source,
            ONLINE_SCALAR_SOURCE,
            reward_detail["reward"],
            reward_detail["resolved_scalar_score"],
            reward_detail["aggregate_scalar_score"],
            reward_detail["S"],
            reward_detail["P"],
        )
        return float(reward_detail["reward"])
    except Exception as exc:  # pragma: no cover - service/runtime dependent
        LOGGER.exception("Verifier reward fallback to -1 due to error: %s", exc)
        return -1.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute planner reward for one planner output.")
    parser.add_argument("--solution_file", default=None)
    parser.add_argument("--solution_text", default=None)
    parser.add_argument("--extra_info_json", default="{}")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(force=True)
    if bool(args.solution_file) == bool(args.solution_text):
        raise SystemExit("Provide exactly one of --solution_file or --solution_text.")
    solution_text = args.solution_text if args.solution_text is not None else open(args.solution_file, "r", encoding="utf-8").read()
    score = compute_score("cli", solution_text, {}, json.loads(args.extra_info_json))
    print(json.dumps({"reward": score}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
