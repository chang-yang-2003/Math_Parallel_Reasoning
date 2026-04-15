from __future__ import annotations

import argparse
from typing import Any

from project.executors.merger_prompts import build_merger_messages
from project.utils.io_utils import openai_chat_completion, read_jsonl, write_jsonl
from project.utils.logging_utils import get_logger, setup_logging
from project.utils.math_answer_utils import compare_answers


LOGGER = get_logger("project.executors.run_merger_batch")
UNSAFE_SUMMARY_SOURCES = {"think_empty_tail", "think_unclosed", "no_tag"}


def has_unsafe_solver_summaries(branch_outputs: list[dict[str, Any]]) -> bool:
    return any(str(item.get("summary_source") or "") in UNSAFE_SUMMARY_SOURCES for item in branch_outputs)


def merge_once(
    api_base: str,
    model_name: str,
    original_problem: str,
    planner_graph: dict[str, Any],
    branch_outputs: list[dict[str, Any]],
    max_tokens: int,
) -> dict[str, Any]:
    response = openai_chat_completion(
        api_base=api_base,
        model=model_name,
        messages=build_merger_messages(original_problem, planner_graph, branch_outputs),
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
    )
    text = response["choices"][0]["message"]["content"]
    return {"final_answer_text": text, **compare_answers(text, None)}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run merger inference and compute leave-one-branch-out contribution.")
    parser.add_argument("--merger_inputs_file", required=True)
    parser.add_argument("--branch_results_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--api_base", default="http://127.0.0.1:8103/v1")
    parser.add_argument("--served_model_name", default="merger")
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--compute_leave_one_out", action="store_true")
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    merger_inputs = read_jsonl(args.merger_inputs_file)
    branch_results = read_jsonl(args.branch_results_file)

    branches_by_candidate: dict[str, list[dict[str, Any]]] = {}
    for row in branch_results:
        branches_by_candidate.setdefault(row["candidate_id"], []).append(row)

    outputs: list[dict[str, Any]] = []
    skipped_candidates = 0
    for row in merger_inputs:
        branch_outputs = sorted(branches_by_candidate.get(row["candidate_id"], []), key=lambda item: int(item["branch_id"]))
        if has_unsafe_solver_summaries(branch_outputs):
            skipped_candidates += 1
            LOGGER.warning(
                "Skipping merger for candidate %s due to unsafe solver summaries: %s",
                row["candidate_id"],
                [item.get("summary_source") for item in branch_outputs],
            )
            continue
        full_result = merge_once(args.api_base, args.served_model_name, row["original_problem"], row["planner_graph"], branch_outputs, args.max_tokens)
        full_compare = compare_answers(full_result["final_answer_text"], row.get("answer_key"))
        full_result.update(full_compare)

        loo_scores: list[float] = []
        loo_results: list[dict[str, Any]] = []
        if args.compute_leave_one_out and len(branch_outputs) > 1:
            for drop_index in range(len(branch_outputs)):
                reduced_outputs = [item for idx, item in enumerate(branch_outputs) if idx != drop_index]
                reduced_result = merge_once(args.api_base, args.served_model_name, row["original_problem"], row["planner_graph"], reduced_outputs, args.max_tokens)
                reduced_compare = compare_answers(reduced_result["final_answer_text"], row.get("answer_key"))
                reduced_result.update(reduced_compare)
                full_correct = float(full_result["final_correct"] or 0.0)
                reduced_correct = float(reduced_result["final_correct"] or 0.0)
                loo_scores.append(max(0.0, full_correct - reduced_correct))
                loo_results.append(
                    {
                        "dropped_branch_id": branch_outputs[drop_index]["branch_id"],
                        **reduced_result,
                    }
                )
        if loo_scores:
            branch_contribution = sum(loo_scores) / len(loo_scores)
        elif len(branch_outputs) == 1:
            branch_contribution = 1.0 if float(full_result["final_correct"] or 0.0) >= 1.0 else 0.0
        else:
            branch_contribution = 0.0

        outputs.append(
            {
                "problem_id": row["problem_id"],
                "candidate_id": row["candidate_id"],
                "branch_outputs": branch_outputs,
                "final_answer_text": full_result["final_answer_text"],
                "extracted_answer": full_result["extracted_answer"],
                "final_correct": full_result["final_correct"],
                "comparison_method": full_result["comparison_method"],
                "branch_contribution": branch_contribution,
                "leave_one_out_results": loo_results,
            }
        )
    write_jsonl(args.output_file, outputs)
    LOGGER.info("Wrote %d merger results to %s | skipped_candidates=%d", len(outputs), args.output_file, skipped_candidates)


if __name__ == "__main__":
    main()
