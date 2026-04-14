from __future__ import annotations

import argparse
import json
from typing import Any


MERGER_SYSTEM_PROMPT = """You are a math solution merger.

You receive:
1. the original problem,
2. the planner graph,
3. concise summaries of each solver branch (the solver's chain-of-thought has been stripped; only the final-answer portion remains).

Your job is to combine the branch summaries into one final answer.
Do not redesign the planner graph.
Prefer a clean final result and extract a boxed answer when appropriate."""


def _compact_branch(branch: dict[str, Any]) -> dict[str, Any]:
    summary = branch.get("branch_summary") or branch.get("branch_output_text") or ""
    return {
        "branch_id": branch.get("branch_id"),
        "role": branch.get("branch_role"),
        "summary": summary,
        "answer": branch.get("extracted_answer"),
    }


def build_merger_user_content(original_problem: str, planner_graph: dict[str, Any], branch_outputs: list[dict[str, Any]]) -> str:
    compact = [_compact_branch(b) for b in branch_outputs]
    return "\n".join(
        [
            "Original problem:",
            original_problem.strip(),
            "",
            "Planner graph:",
            json.dumps(planner_graph, ensure_ascii=False, indent=2),
            "",
            "Branch summaries:",
            json.dumps(compact, ensure_ascii=False, indent=2),
        ]
    )


def build_merger_messages(original_problem: str, planner_graph: dict[str, Any], branch_outputs: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": MERGER_SYSTEM_PROMPT},
        {"role": "user", "content": build_merger_user_content(original_problem, planner_graph, branch_outputs)},
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render merger prompt messages.")
    parser.add_argument("--problem", required=True)
    parser.add_argument("--planner_graph_json", required=True)
    parser.add_argument("--branch_outputs_json", required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    planner_graph = json.loads(args.planner_graph_json)
    branch_outputs = json.loads(args.branch_outputs_json)
    print(json.dumps(build_merger_messages(args.problem, planner_graph, branch_outputs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
