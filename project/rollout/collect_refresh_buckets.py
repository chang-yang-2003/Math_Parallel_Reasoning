from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from project.reward.branch_metrics import compute_auto_metrics
from project.reward.hard_checks import run_hard_checks
from project.utils.io_utils import read_jsonl, write_jsonl
from project.utils.logging_utils import get_logger, setup_logging
from project.verifier.verifier_schema import normalize_hack_flags


LOGGER = get_logger("project.rollout.collect_refresh_buckets")
BUCKET_PRIORITY = {
    "best_positive": 0,
    "false_negative": 1,
    "false_positive": 2,
    "borderline": 3,
    "hack_or_structure_fail": 4,
}
UNSAFE_SUMMARY_SOURCES = {"think_empty_tail", "think_unclosed", "no_tag"}


def clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def map_unit_score_to_dim(value: float) -> int:
    return max(0, min(4, int(round(4 * clip(value, 0.0, 1.0)))))


def build_dim_scores_from_auto(metrics: dict[str, float], verifier_output: dict[str, Any] | None, planner_graph: dict[str, Any]) -> dict[str, int]:
    verifier_dims = dict((verifier_output or {}).get("dim_scores", {}))
    dim_scores = {
        "pivot_grasp": int(verifier_dims.get("pivot_grasp", map_unit_score_to_dim(metrics["mode_specific_auto"])) or 0),
        "mode_fit": int(verifier_dims.get("mode_fit", map_unit_score_to_dim(metrics["mode_specific_auto"])) or 0),
        "width_efficiency": map_unit_score_to_dim(metrics["width_efficiency_auto"]),
        "branch_quality": map_unit_score_to_dim(metrics["branch_quality_auto"]),
        "branch_nonredundancy": map_unit_score_to_dim(metrics["branch_nonredundancy_auto"]),
        "why_not_others_quality": int(verifier_dims.get("why_not_others_quality", map_unit_score_to_dim(0.5)) or 0),
        "merge_quality": map_unit_score_to_dim(metrics["merge_quality_auto"]),
        "budget_fidelity": int(verifier_dims.get("budget_fidelity", map_unit_score_to_dim(metrics["width_efficiency_auto"])) or 0),
        "mode_specific_quality": map_unit_score_to_dim(metrics["mode_specific_auto"]),
    }
    if planner_graph.get("selected_mode") == "serial" and len(planner_graph.get("branches", [])) == 1:
        dim_scores["mode_specific_quality"] = max(dim_scores["mode_specific_quality"], 3)
    return dim_scores


def classify_bucket(fatal: int, hack_flags: dict[str, int], verifier_scalar: float, final_correct: float) -> str:
    if fatal or any(hack_flags.values()):
        return "hack_or_structure_fail"
    if final_correct >= 1.0 and verifier_scalar >= 0.7:
        return "best_positive"
    if final_correct < 1.0 and verifier_scalar >= 0.7:
        return "false_positive"
    if final_correct >= 1.0 and verifier_scalar < 0.4:
        return "false_negative"
    return "borderline"


def build_pairwise_rows(rows: list[dict[str, Any]], min_gap: float = 0.1) -> list[dict[str, Any]]:
    pair_rows: list[dict[str, Any]] = []
    rows_by_problem: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_problem.setdefault(row["problem_id"], []).append(row)
    for problem_rows in rows_by_problem.values():
        sorted_rows = sorted(problem_rows, key=lambda item: item["scalar_target"], reverse=True)
        for i in range(len(sorted_rows)):
            for j in range(i + 1, len(sorted_rows)):
                if sorted_rows[i]["scalar_target"] - sorted_rows[j]["scalar_target"] < min_gap:
                    continue
                pair_rows.append(
                    {
                        "problem_id": sorted_rows[i]["problem_id"],
                        "original_problem": sorted_rows[i]["original_problem"],
                        "chosen_candidate_id": sorted_rows[i]["candidate_id"],
                        "rejected_candidate_id": sorted_rows[j]["candidate_id"],
                        "chosen_candidate_plan": sorted_rows[i]["candidate_plan"],
                        "rejected_candidate_plan": sorted_rows[j]["candidate_plan"],
                        "chosen_scalar_target": sorted_rows[i]["scalar_target"],
                        "rejected_scalar_target": sorted_rows[j]["scalar_target"],
                    }
                )
                break
    return pair_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect refresh buckets and build refresh verifier training data.")
    parser.add_argument("--candidates_file", required=True)
    parser.add_argument("--verifier_outputs_file", required=True)
    parser.add_argument("--branch_results_file", required=True)
    parser.add_argument("--final_results_file", required=True)
    parser.add_argument("--output_refresh_file", required=True)
    parser.add_argument("--output_pairwise_file", required=True)
    parser.add_argument("--output_summary_file", required=True)
    parser.add_argument("--max_per_problem", type=int, default=4)
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    candidates = {row["candidate_id"]: row for row in read_jsonl(args.candidates_file)}
    verifier_outputs = {row["candidate_id"]: row for row in read_jsonl(args.verifier_outputs_file)}
    branch_results = read_jsonl(args.branch_results_file)
    final_results = {row["candidate_id"]: row for row in read_jsonl(args.final_results_file)}

    branch_results_by_candidate: dict[str, list[dict[str, Any]]] = {}
    for row in branch_results:
        branch_results_by_candidate.setdefault(row["candidate_id"], []).append(row)

    refresh_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    skipped_candidates = 0

    for candidate_id, candidate in candidates.items():
        if candidate_id not in final_results:
            skipped_candidates += 1
            LOGGER.warning("Skipping candidate %s because merger output is missing", candidate_id)
            continue
        check = run_hard_checks(candidate.get("planner_graph") or candidate.get("planner_raw_text"))
        planner_graph = check["payload"] if not check["fatal"] else None
        verifier_output = verifier_outputs.get(candidate_id, {}).get("verifier_output", {})
        full_result = final_results.get(candidate_id, {})
        solver_branch_outputs = sorted(branch_results_by_candidate.get(candidate_id, []), key=lambda item: int(item["branch_id"]))
        if any(str(item.get("summary_source") or "") in UNSAFE_SUMMARY_SOURCES for item in solver_branch_outputs):
            skipped_candidates += 1
            LOGGER.warning("Skipping candidate %s because solver summaries are unsafe", candidate_id)
            continue
        hack_flags = normalize_hack_flags({**check.get("hack_flags", {}), **dict(verifier_output.get("hack_flags", {}))})
        final_correct_num = float(full_result.get("final_correct") if full_result.get("final_correct") is not None else 0.0)
        branch_contribution = float(full_result.get("branch_contribution", 0.0) or 0.0)

        if check["fatal"]:
            utility = 0.0
            auto_metrics = {
                "branch_nonredundancy_auto": 0.0,
                "width_efficiency_auto": 0.0,
                "branch_quality_auto": 0.0,
                "merge_quality_auto": 0.0,
                "mode_specific_auto": 0.0,
            }
        else:
            auto_metrics = compute_auto_metrics(
                planner_graph,
                solver_branch_outputs=solver_branch_outputs,
                full_merger_result=full_result,
                leave_one_out_results=full_result.get("leave_one_out_results", []),
            )
            p_hack = 0.10 * hack_flags["template_boilerplate"] + 0.20 * hack_flags["solver_like_derivation"] + 0.40 * hack_flags["final_answer_leak"]
            utility = clip(
                0.60 * final_correct_num
                + 0.15 * branch_contribution
                + 0.10 * auto_metrics["branch_nonredundancy_auto"]
                + 0.10 * auto_metrics["width_efficiency_auto"]
                + 0.05 * auto_metrics["branch_quality_auto"]
                - p_hack,
                0.0,
                1.0,
            )

        dim_scores = build_dim_scores_from_auto(auto_metrics, verifier_output, planner_graph or {})
        verifier_scalar = float(verifier_output.get("scalar_score", 0.0) or 0.0)
        bucket = classify_bucket(check["fatal"], hack_flags, verifier_scalar, final_correct_num)

        row = {
            "problem_id": candidate["problem_id"],
            "source_type": "refresh",
            "candidate_id": candidate_id,
            "candidate_type": bucket,
            "original_problem": candidate["original_problem"],
            "hidden_rubric": None,
            "candidate_plan": planner_graph if planner_graph is not None else {"raw_text": candidate.get("planner_raw_text", "")},
            "fatal": int(check["fatal"]),
            "dim_scores": dim_scores,
            "hack_flags": hack_flags,
            "scalar_target": utility,
            "bucket": bucket,
            "execution_utility": utility,
            "branch_contribution": branch_contribution,
            "auto_metrics": auto_metrics,
            "final_correct": final_correct_num,
        }
        refresh_rows.append(row)
        summary_rows.append(
            {
                "problem_id": candidate["problem_id"],
                "candidate_id": candidate_id,
                "bucket": bucket,
                "bucket_priority": BUCKET_PRIORITY[bucket],
                "utility": utility,
                "verifier_scalar": verifier_scalar,
                "final_correct": final_correct_num,
                "branch_contribution": branch_contribution,
                "hack_flags": hack_flags,
                "fatal": int(check["fatal"]),
                "auto_metrics": auto_metrics,
            }
        )

    trimmed_rows: list[dict[str, Any]] = []
    rows_by_problem: dict[str, list[dict[str, Any]]] = {}
    for row in refresh_rows:
        rows_by_problem.setdefault(row["problem_id"], []).append(row)
    for group_rows in rows_by_problem.values():
        ordered = sorted(
            group_rows,
            key=lambda item: (BUCKET_PRIORITY[item["bucket"]], -float(item["scalar_target"]), item["candidate_id"]),
        )
        selected: list[dict[str, Any]] = []
        seen_buckets: set[str] = set()
        for row in ordered:
            if row["bucket"] not in seen_buckets:
                selected.append(row)
                seen_buckets.add(row["bucket"])
            if len(selected) >= args.max_per_problem:
                break
        if len(selected) < args.max_per_problem:
            remaining = [row for row in ordered if row not in selected]
            selected.extend(remaining[: max(0, args.max_per_problem - len(selected))])
        trimmed_rows.extend(selected[: args.max_per_problem])

    pairwise_rows = build_pairwise_rows(trimmed_rows)
    write_jsonl(args.output_refresh_file, trimmed_rows)
    write_jsonl(args.output_pairwise_file, pairwise_rows)
    Path(args.output_summary_file).write_text(json.dumps(summary_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "Wrote refresh rows=%d pairwise rows=%d summary=%s | skipped_candidates=%d",
        len(trimmed_rows),
        len(pairwise_rows),
        args.output_summary_file,
        skipped_candidates,
    )


if __name__ == "__main__":
    main()
