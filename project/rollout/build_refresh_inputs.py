from __future__ import annotations

import argparse
from typing import Any

from project.reward.hard_checks import run_hard_checks
from project.utils.io_utils import read_jsonl, write_jsonl
from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.rollout.build_refresh_inputs")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build solver and merger inputs from planner refresh candidates.")
    parser.add_argument("--candidates_file", required=True)
    parser.add_argument("--solver_output_file", required=True)
    parser.add_argument("--merger_output_file", required=True)
    parser.add_argument("--checks_output_file", default=None)
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    candidates = read_jsonl(args.candidates_file)
    solver_rows: list[dict[str, Any]] = []
    merger_rows: list[dict[str, Any]] = []
    check_rows: list[dict[str, Any]] = []

    for candidate in candidates:
        solution = candidate.get("planner_graph") or candidate.get("planner_raw_text")
        check = run_hard_checks(solution)
        check_rows.append({"problem_id": candidate["problem_id"], "candidate_id": candidate["candidate_id"], **check})
        if check["fatal"]:
            continue
        planner_graph = check["payload"]
        for branch in planner_graph["branches"]:
            solver_rows.append(
                {
                    "problem_id": candidate["problem_id"],
                    "candidate_id": candidate["candidate_id"],
                    "branch_id": branch["id"],
                    "branch_role": branch.get("role"),
                    "branch_input_text": branch["input_text"],
                }
            )
        merger_rows.append(
            {
                "problem_id": candidate["problem_id"],
                "candidate_id": candidate["candidate_id"],
                "original_problem": candidate["original_problem"],
                "planner_graph": planner_graph,
                "answer_key": candidate.get("answer_key"),
            }
        )

    write_jsonl(args.solver_output_file, solver_rows)
    write_jsonl(args.merger_output_file, merger_rows)
    if args.checks_output_file:
        write_jsonl(args.checks_output_file, check_rows)
    LOGGER.info("Built solver_rows=%d merger_rows=%d", len(solver_rows), len(merger_rows))


if __name__ == "__main__":
    main()

