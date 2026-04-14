from __future__ import annotations

import argparse
import json
from typing import Any

from tools.convert_graph_json_to_trl_sft import build_system_prompt


def build_user_prompt(original_problem: str, budget: str = "mid") -> str:
    return f"Domain: math\nBudget: {budget}\n\nProblem:\n{original_problem.strip()}"


def build_planner_messages(original_problem: str, budget: str = "mid") -> list[dict[str, str]]:
    return [
        {"role": "system", "content": build_system_prompt(budget)},
        {"role": "user", "content": build_user_prompt(original_problem, budget=budget)},
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render planner prompt messages.")
    parser.add_argument("--problem", required=True)
    parser.add_argument("--budget", default="mid", choices=["mid", "high"])
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    messages = build_planner_messages(args.problem, budget=args.budget)
    print(json.dumps(messages, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
