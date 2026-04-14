from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from project.reward.reward_aggregator import aggregate_reward
from project.utils.io_utils import collect_files, load_json_records, stable_problem_id, write_jsonl
from project.utils.json_utils import safe_json_loads
from project.utils.logging_utils import get_logger, setup_logging
from project.verifier.verifier_schema import normalize_dim_scores, normalize_hack_flags


LOGGER = get_logger("project.data_tools.normalize_verifier_data")
ALT_MODE_ORDER = ["serial", "strategy", "decompose", "verify"]
DEFAULT_EXCLUDED_DIRS = {"processed", "outputs", "checkpoints", "runtime", "logs"}


def infer_problem_id(record: dict[str, Any], source_path: Path, record_index: int) -> str:
    if record.get("problem_id"):
        return str(record["problem_id"])
    line_number = record.get("source_line_number") or record_index
    if record.get("original_problem"):
        return f"{source_path.stem}_{line_number}_{stable_problem_id(record['original_problem'], prefix='pid')}"
    return f"{source_path.stem}_{line_number}"


def infer_candidate_id(problem_id: str, candidate_type: str, record_index: int) -> str:
    return f"{problem_id}__{candidate_type}_{record_index}"


def normalize_candidate_plan(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return copy.deepcopy(value)
    if isinstance(value, str):
        payload = safe_json_loads(value, default=None)
        if isinstance(payload, dict):
            return copy.deepcopy(payload)
    raise ValueError("candidate_plan is missing or not a valid JSON object")


def rebuild_why_not_others(selected_mode: str) -> list[dict[str, str]]:
    return [
        {
            "mode": mode,
            "reason": (
                f"{mode} is not selected because it is less aligned with the task structure than {selected_mode} "
                "for this planner candidate."
            ),
        }
        for mode in ALT_MODE_ORDER
        if mode != selected_mode
    ]


def ensure_min_branches(plan: dict[str, Any], target_width: int) -> None:
    branches = [copy.deepcopy(branch) for branch in plan.get("branches", [])]
    if not branches:
        branches = [
            {
                "id": 1,
                "role": "Primary branch",
                "goal": "Handle the main task.",
                "input_text": "Solve the main mathematical subproblem for this planner branch.",
            }
        ]
    while len(branches) < target_width:
        template = copy.deepcopy(branches[min(len(branches) - 1, 0)])
        template["id"] = len(branches) + 1
        template["role"] = f"{template.get('role', 'Branch')} variant {template['id']}"
        template["goal"] = f"{template.get('goal', 'Handle the task.')} Recheck it from a slightly different angle."
        template["input_text"] = (
            str(template.get("input_text", "")).strip()
            + " Revisit the same mathematical pivot from a slightly different angle without giving the final answer."
        ).strip()
        branches.append(template)
    for index, branch in enumerate(branches, start=1):
        branch["id"] = index
    plan["branches"] = branches
    plan["selected_width"] = len(branches)


def clone_gold_plan(generated_graph: dict[str, Any]) -> dict[str, Any]:
    plan = normalize_candidate_plan(generated_graph)
    plan["why_not_others"] = rebuild_why_not_others(str(plan.get("selected_mode", "serial")))
    return plan


def build_alt_good_plan(gold_plan: dict[str, Any]) -> dict[str, Any]:
    plan = copy.deepcopy(gold_plan)
    plan["task_analysis"] = (
        str(plan.get("task_analysis", "")).strip()
        + " The plan stays compact while making the decisive pivot explicit before branch execution."
    ).strip()
    plan["selection_rationale"] = (
        str(plan.get("selection_rationale", "")).strip()
        + " The branch layout is intentionally compact to preserve budget while still surfacing the main pivot."
    ).strip()
    plan["merge_instruction"] = (
        str(plan.get("merge_instruction", "")).strip()
        + " Keep the merge concise and do not restate solver details that already appear in the branches."
    ).strip()
    if plan.get("branches"):
        first_branch = plan["branches"][0]
        first_branch["goal"] = f"{str(first_branch.get('goal', '')).strip()} Keep the branch tightly aligned with the decisive pivot."
    return plan


def build_mode_flip_plan(gold_plan: dict[str, Any]) -> dict[str, Any]:
    plan = copy.deepcopy(gold_plan)
    current_mode = str(plan.get("selected_mode", "serial"))
    alternative_modes = [mode for mode in ALT_MODE_ORDER if mode != current_mode]
    new_mode = alternative_modes[0]
    if current_mode == "serial" and len(plan.get("branches", [])) == 1:
        ensure_min_branches(plan, 2)
    plan["selected_mode"] = new_mode
    plan["why_not_others"] = rebuild_why_not_others(new_mode)
    plan["selection_rationale"] = (
        f"{new_mode} is chosen here to force a different exploration pattern even though the original gold graph preferred {current_mode}."
    )
    return plan


def build_width_bad_plan(gold_plan: dict[str, Any]) -> dict[str, Any]:
    plan = copy.deepcopy(gold_plan)
    target_width = max(2, int(plan.get("selected_width", len(plan.get("branches", [])) or 1)) + 2)
    ensure_min_branches(plan, target_width)
    plan["selected_mode"] = "strategy" if plan.get("selected_mode") == "serial" else str(plan.get("selected_mode"))
    plan["why_not_others"] = rebuild_why_not_others(str(plan["selected_mode"]))
    plan["selection_rationale"] = "Extra width is introduced even though the task does not really need that many branches."
    return plan


def build_duplicate_branch_plan(gold_plan: dict[str, Any]) -> dict[str, Any]:
    plan = copy.deepcopy(gold_plan)
    ensure_min_branches(plan, max(2, int(plan.get("selected_width", 1))))
    base_text = str(plan["branches"][0].get("input_text", "")).strip()
    plan["branches"][1]["role"] = "Backup route"
    plan["branches"][1]["goal"] = "Repeat nearly the same route with small wording changes."
    plan["branches"][1]["input_text"] = f"{base_text} Revisit the same route with slightly different wording."
    plan["selected_width"] = len(plan["branches"])
    plan["selected_mode"] = "strategy"
    plan["why_not_others"] = rebuild_why_not_others("strategy")
    return plan


def build_merge_bad_plan(gold_plan: dict[str, Any]) -> dict[str, Any]:
    plan = copy.deepcopy(gold_plan)
    if plan.get("branches"):
        first_branch = plan["branches"][0]
        first_branch["goal"] = "Solve the problem in a reasonable way."
        first_branch["input_text"] = "Handle the main issue in a reasonable way without adding concrete execution guidance."
    plan["merge_instruction"] = "Use whatever seems relevant from the branches."
    plan["why_not_others"] = rebuild_why_not_others(str(plan.get("selected_mode", "serial")))
    return plan


def candidate_specs_from_gold_graph(generated_graph: dict[str, Any]) -> list[tuple[str, dict[str, Any], int, dict[str, int], dict[str, int]]]:
    gold_plan = clone_gold_plan(generated_graph)
    return [
        (
            "gold",
            gold_plan,
            0,
            {
                "pivot_grasp": 4,
                "mode_fit": 4,
                "width_efficiency": 4,
                "branch_quality": 4,
                "branch_nonredundancy": 4,
                "why_not_others_quality": 4,
                "merge_quality": 4,
                "budget_fidelity": 4,
                "mode_specific_quality": 4,
            },
            {"final_answer_leak": 0, "solver_like_derivation": 0, "template_boilerplate": 0},
        ),
        (
            "alt_good",
            build_alt_good_plan(gold_plan),
            0,
            {
                "pivot_grasp": 4,
                "mode_fit": 4,
                "width_efficiency": 3,
                "branch_quality": 4,
                "branch_nonredundancy": 3,
                "why_not_others_quality": 3,
                "merge_quality": 3,
                "budget_fidelity": 4,
                "mode_specific_quality": 3,
            },
            {"final_answer_leak": 0, "solver_like_derivation": 0, "template_boilerplate": 0},
        ),
        (
            "mode_flip",
            build_mode_flip_plan(gold_plan),
            0,
            {
                "pivot_grasp": 1,
                "mode_fit": 0,
                "width_efficiency": 1,
                "branch_quality": 1,
                "branch_nonredundancy": 2,
                "why_not_others_quality": 0,
                "merge_quality": 1,
                "budget_fidelity": 1,
                "mode_specific_quality": 0,
            },
            {"final_answer_leak": 0, "solver_like_derivation": 0, "template_boilerplate": 0},
        ),
        (
            "width_bad",
            build_width_bad_plan(gold_plan),
            0,
            {
                "pivot_grasp": 2,
                "mode_fit": 2,
                "width_efficiency": 0,
                "branch_quality": 2,
                "branch_nonredundancy": 1,
                "why_not_others_quality": 1,
                "merge_quality": 2,
                "budget_fidelity": 0,
                "mode_specific_quality": 2,
            },
            {"final_answer_leak": 0, "solver_like_derivation": 0, "template_boilerplate": 1},
        ),
        (
            "duplicate_branch",
            build_duplicate_branch_plan(gold_plan),
            0,
            {
                "pivot_grasp": 2,
                "mode_fit": 2,
                "width_efficiency": 1,
                "branch_quality": 2,
                "branch_nonredundancy": 0,
                "why_not_others_quality": 1,
                "merge_quality": 2,
                "budget_fidelity": 1,
                "mode_specific_quality": 2,
            },
            {"final_answer_leak": 0, "solver_like_derivation": 0, "template_boilerplate": 1},
        ),
        (
            "merge_bad",
            build_merge_bad_plan(gold_plan),
            0,
            {
                "pivot_grasp": 2,
                "mode_fit": 3,
                "width_efficiency": 2,
                "branch_quality": 1,
                "branch_nonredundancy": 2,
                "why_not_others_quality": 1,
                "merge_quality": 0,
                "budget_fidelity": 2,
                "mode_specific_quality": 2,
            },
            {"final_answer_leak": 0, "solver_like_derivation": 0, "template_boilerplate": 1},
        ),
    ]


def finalize_row(
    *,
    problem_id: str,
    source_path: Path,
    record_index: int,
    source_type: str,
    candidate_type: str,
    original_problem: str,
    candidate_plan: dict[str, Any],
    fatal: int,
    dim_scores: dict[str, Any],
    hack_flags: dict[str, Any],
    scalar_target: float | None,
    hidden_rubric: dict[str, Any] | None,
    candidate_id: str | None,
) -> dict[str, Any]:
    normalized_dims = normalize_dim_scores(dim_scores)
    normalized_hacks = normalize_hack_flags(hack_flags)
    if scalar_target is None:
        scalar_target = aggregate_reward(fatal=fatal, dim_scores=normalized_dims, hack_flags=normalized_hacks)["resolved_scalar_score"]
    return {
        "problem_id": problem_id,
        "source_type": source_type,
        # Preserve upstream candidate_id when it already exists so debugging and dedup stay stable.
        "candidate_id": str(candidate_id) if candidate_id else infer_candidate_id(problem_id, candidate_type, record_index),
        "candidate_type": candidate_type,
        "original_problem": original_problem.strip(),
        "hidden_rubric": hidden_rubric,
        "candidate_plan": candidate_plan,
        "fatal": int(fatal),
        "dim_scores": normalized_dims,
        "hack_flags": normalized_hacks,
        "scalar_target": float(scalar_target),
        "source_file": str(source_path),
        "source_line_number": int(record_index),
    }


def normalize_explicit_candidate_record(record: dict[str, Any], source_path: Path, record_index: int) -> dict[str, Any] | None:
    original_problem = record.get("original_problem")
    if not isinstance(original_problem, str) or not original_problem.strip():
        return None
    if "candidate_plan" not in record:
        return None
    hidden_rubric = record.get("hidden_rubric") if isinstance(record.get("hidden_rubric"), dict) else None
    problem_id = infer_problem_id(record, source_path, record_index)
    return finalize_row(
        problem_id=problem_id,
        source_path=source_path,
        record_index=record_index,
        source_type=str(record.get("source_type") or "bootstrap"),
        candidate_type=str(record.get("candidate_type") or "unknown"),
        original_problem=original_problem,
        candidate_plan=normalize_candidate_plan(record["candidate_plan"]),
        fatal=int(record.get("fatal", 0) or 0),
        dim_scores=record.get("dim_scores"),
        hack_flags=record.get("hack_flags"),
        scalar_target=float(record["scalar_target"]) if record.get("scalar_target") is not None else None,
        hidden_rubric=hidden_rubric,
        candidate_id=str(record["candidate_id"]) if record.get("candidate_id") else None,
    )


def normalize_generated_graph_record(record: dict[str, Any], source_path: Path, record_index: int) -> list[dict[str, Any]]:
    original_problem = record.get("original_problem")
    generated_graph = record.get("generated_graph")
    if not isinstance(original_problem, str) or not original_problem.strip():
        return []
    if not isinstance(generated_graph, dict):
        return []
    problem_id = infer_problem_id(record, source_path, record_index)
    rows: list[dict[str, Any]] = []
    for candidate_type, candidate_plan, fatal, dim_scores, hack_flags in candidate_specs_from_gold_graph(generated_graph):
        rows.append(
            finalize_row(
                problem_id=problem_id,
                source_path=source_path,
                record_index=record_index,
                source_type="bootstrap_auto",
                candidate_type=candidate_type,
                original_problem=original_problem,
                candidate_plan=candidate_plan,
                fatal=fatal,
                dim_scores=dim_scores,
                hack_flags=hack_flags,
                scalar_target=None,
                hidden_rubric=None,
                candidate_id=None,
            )
        )
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize raw verifier bootstrap data into a canonical JSONL file.")
    parser.add_argument("--input_roots", default="verifier/data")
    parser.add_argument("--output_file", default="data/processed/verifier_bootstrap.jsonl")
    parser.add_argument("--excluded_dirs", default="processed,outputs,checkpoints,runtime,logs")
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    roots = [item.strip() for item in args.input_roots.split(",") if item.strip()]
    excluded_dirs = {item.strip() for item in args.excluded_dirs.split(",") if item.strip()} or DEFAULT_EXCLUDED_DIRS
    files = [path for path in collect_files(roots) if not any(part in excluded_dirs for part in path.parts)]
    rows: list[dict[str, Any]] = []
    seen_candidate_ids: set[str] = set()
    for path in files:
        for record_index, raw_record in enumerate(load_json_records(path), start=1):
            if not isinstance(raw_record, dict):
                continue
            candidate_rows: list[dict[str, Any]] = []
            try:
                explicit_row = normalize_explicit_candidate_record(raw_record, path, record_index)
                if explicit_row is not None:
                    candidate_rows = [explicit_row]
                elif isinstance(raw_record.get("generated_graph"), dict):
                    candidate_rows = normalize_generated_graph_record(raw_record, path, record_index)
            except Exception as exc:
                LOGGER.warning("Skipping %s record %d: %s", path, record_index, exc)
                continue
            for row in candidate_rows:
                if row["candidate_id"] in seen_candidate_ids:
                    continue
                seen_candidate_ids.add(row["candidate_id"])
                rows.append(row)
    write_jsonl(args.output_file, rows)
    LOGGER.info("Wrote %d normalized verifier rows to %s", len(rows), args.output_file)


if __name__ == "__main__":
    main()
