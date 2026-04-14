from __future__ import annotations

import argparse
import json
import math
import re
from typing import Any

from project.utils.metrics_utils import clip


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")
REFUSAL_HINTS = ["i cannot", "i can't", "unable", "sorry", "cannot solve", "cannot determine"]


def tokenize(text: str) -> set[str]:
    return {match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)}


def jaccard_similarity(text_a: str, text_b: str) -> float:
    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def branch_nonredundancy_auto(branches: list[dict[str, Any]], solver_branch_outputs: list[dict[str, Any]]) -> float:
    if len(branches) <= 1:
        return 1.0
    similarities: list[float] = []
    output_texts = {int(item["branch_id"]): str(item.get("branch_output_text", "")) for item in solver_branch_outputs}
    for i in range(len(branches)):
        for j in range(i + 1, len(branches)):
            branch_sim = jaccard_similarity(str(branches[i].get("input_text", "")), str(branches[j].get("input_text", "")))
            output_sim = jaccard_similarity(output_texts.get(i + 1, ""), output_texts.get(j + 1, ""))
            similarities.append(0.5 * branch_sim + 0.5 * output_sim)
    if not similarities:
        return 1.0
    return clip(1.0 - sum(similarities) / len(similarities), 0.0, 1.0)


def width_efficiency_auto(planner_graph: dict[str, Any], full_merger_result: dict[str, Any], leave_one_out_results: list[dict[str, Any]]) -> float:
    mode = planner_graph.get("selected_mode")
    width = int(planner_graph.get("selected_width", 0) or 0)
    full_correct = float(full_merger_result.get("final_correct") or 0.0)
    avg_drop = 0.0
    if leave_one_out_results:
        drops = [max(0.0, full_correct - float(item.get("final_correct") or 0.0)) for item in leave_one_out_results]
        avg_drop = sum(drops) / len(drops)

    if mode == "serial":
        base = 1.0 if width == 1 else clip(1.0 - 0.25 * abs(width - 1), 0.0, 1.0)
    elif mode == "verify":
        base = 1.0 if width in {2, 3} else clip(1.0 - 0.15 * abs(width - 2), 0.0, 1.0)
    else:
        base = clip(1.0 - 0.10 * max(0, width - 3), 0.0, 1.0)
    usefulness_bonus = 0.3 * avg_drop if full_correct >= 1.0 else 0.15 * avg_drop
    return clip(base + usefulness_bonus, 0.0, 1.0)


def branch_quality_auto(branches: list[dict[str, Any]], solver_branch_outputs: list[dict[str, Any]]) -> float:
    if not branches:
        return 0.0
    outputs_by_id = {int(item["branch_id"]): item for item in solver_branch_outputs}
    scores: list[float] = []
    for index, branch in enumerate(branches, start=1):
        solver_output = outputs_by_id.get(index, {})
        output_text = str(solver_output.get("branch_output_text", "")).strip()
        output_lower = output_text.lower()
        nonempty = float(bool(output_text))
        non_refusal = 0.0 if any(hint in output_lower for hint in REFUSAL_HINTS) else 1.0
        has_math_content = 1.0 if any(token in output_text for token in ("=", "\\boxed", "^", "+", "-", "*", "/")) else clip(len(output_text.split()) / 30.0, 0.0, 1.0)
        alignment = 1.0 - jaccard_similarity(
            str(branch.get("role", "")) + " " + str(branch.get("goal", "")),
            output_text,
        )
        alignment = clip(1.0 - alignment, 0.0, 1.0)
        score = 0.25 * nonempty + 0.20 * non_refusal + 0.35 * has_math_content + 0.20 * alignment
        scores.append(score)
    return clip(sum(scores) / len(scores), 0.0, 1.0)


def merge_quality_auto(
    planner_graph: dict[str, Any],
    full_merger_result: dict[str, Any],
    leave_one_out_results: list[dict[str, Any]],
) -> float:
    merge_instruction = str(planner_graph.get("merge_instruction", "")).strip()
    if not merge_instruction:
        return 0.0
    full_correct = float(full_merger_result.get("final_correct") or 0.0)
    extracted = str(full_merger_result.get("extracted_answer") or "").strip()
    answer_present = 1.0 if extracted else 0.0
    sensitivity = 0.0
    if leave_one_out_results:
        deltas = [max(0.0, full_correct - float(item.get("final_correct") or 0.0)) for item in leave_one_out_results]
        sensitivity = sum(deltas) / len(deltas)
    return clip(0.50 * full_correct + 0.20 * answer_present + 0.30 * sensitivity, 0.0, 1.0)


def mode_specific_auto(planner_graph: dict[str, Any], full_merger_result: dict[str, Any], solver_branch_outputs: list[dict[str, Any]]) -> float:
    mode = planner_graph.get("selected_mode")
    branches = planner_graph.get("branches", [])
    full_correct = float(full_merger_result.get("final_correct") or 0.0)
    if mode == "serial":
        return clip((1.0 if len(branches) == 1 else 0.3) * (0.5 + 0.5 * full_correct), 0.0, 1.0)
    if mode == "verify":
        disagreement = 0.0
        if len(solver_branch_outputs) >= 2:
            texts = [str(item.get("branch_output_text", "")) for item in solver_branch_outputs]
            disagreement = 1.0 - sum(jaccard_similarity(texts[i], texts[j]) for i in range(len(texts)) for j in range(i + 1, len(texts))) / max(1, len(texts) * (len(texts) - 1) / 2)
        return clip(0.5 * full_correct + 0.5 * disagreement, 0.0, 1.0)
    if mode == "decompose":
        goal_diversity = len({str(branch.get("goal", "")).lower() for branch in branches}) / max(1, len(branches))
        return clip(0.4 * full_correct + 0.6 * goal_diversity, 0.0, 1.0)
    if mode == "strategy":
        width = max(1, len(branches))
        return clip(0.5 * full_correct + 0.5 * math.log2(width + 1) / 2.0, 0.0, 1.0)
    return 0.0


def compute_auto_metrics(
    planner_graph: dict[str, Any],
    solver_branch_outputs: list[dict[str, Any]] | None = None,
    full_merger_result: dict[str, Any] | None = None,
    leave_one_out_results: list[dict[str, Any]] | None = None,
) -> dict[str, float]:
    solver_branch_outputs = solver_branch_outputs or []
    full_merger_result = full_merger_result or {}
    leave_one_out_results = leave_one_out_results or []
    branches = planner_graph.get("branches", [])
    return {
        "branch_nonredundancy_auto": branch_nonredundancy_auto(branches, solver_branch_outputs),
        "width_efficiency_auto": width_efficiency_auto(planner_graph, full_merger_result, leave_one_out_results),
        "branch_quality_auto": branch_quality_auto(branches, solver_branch_outputs),
        "merge_quality_auto": merge_quality_auto(planner_graph, full_merger_result, leave_one_out_results),
        "mode_specific_auto": mode_specific_auto(planner_graph, full_merger_result, solver_branch_outputs),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute auto branch metrics from a planner graph JSON.")
    parser.add_argument("--planner_graph_json", required=True)
    parser.add_argument("--solver_branch_outputs_json", default="[]")
    parser.add_argument("--full_merger_result_json", default="{}")
    parser.add_argument("--leave_one_out_results_json", default="[]")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    planner_graph = json.loads(args.planner_graph_json)
    solver_branch_outputs = json.loads(args.solver_branch_outputs_json)
    full_merger_result = json.loads(args.full_merger_result_json)
    leave_one_out_results = json.loads(args.leave_one_out_results_json)
    print(
        json.dumps(
            compute_auto_metrics(
                planner_graph,
                solver_branch_outputs=solver_branch_outputs,
                full_merger_result=full_merger_result,
                leave_one_out_results=leave_one_out_results,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
