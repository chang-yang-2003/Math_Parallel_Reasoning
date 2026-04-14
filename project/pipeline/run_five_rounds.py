from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.pipeline.run_five_rounds")
REPO_ROOT = Path(__file__).resolve().parents[2]


def build_env(cuda_visible_devices: str = "0,1") -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
    return env


def run_command(cmd: list[str], env: dict[str, str] | None = None) -> None:
    LOGGER.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env, cwd=REPO_ROOT)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Round 0 plus five automated verifier-planner rounds.")
    parser.add_argument("--base_model_path", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument("--solver_model_path", default="/root/autodl-tmp/models/Qwen3-4B-Thinking-2507")
    parser.add_argument("--solver_strategy", choices=["thinking", "instruct_legacy"], default="thinking")
    parser.add_argument("--planner_init_checkpoint", default="checkpoints/qwen3_4b_graph_planner_lora")
    parser.add_argument("--verifier_init_checkpoint", default=None)
    parser.add_argument("--verifier_train_jsonl", default=None)
    parser.add_argument("--verifier_input_roots", default="verifier/data")
    parser.add_argument("--planner_input_roots", default="RL_data/train_filtered_level6.jsonl")
    parser.add_argument("--planner_rl_file", default="data/processed/planner_rl.parquet")
    parser.add_argument("--planner_problems_file", default="data/processed/planner_problems.jsonl")
    parser.add_argument("--round_count", type=int, default=5)
    parser.add_argument("--rl_train_samples", type=int, default=1000)
    parser.add_argument("--refresh_problem_count", type=int, default=256)
    parser.add_argument("--planner_rollout_candidates", type=int, default=4)
    parser.add_argument("--planner_grpo_group_size", type=int, default=8)
    parser.add_argument("--verifier_train_devices", default="0")
    parser.add_argument("--verifier_service_devices", default="2,3")
    parser.add_argument("--verifier_service_tp", type=int, default=2)
    parser.add_argument("--verifier_service_max_model_len", type=int, default=16384)
    parser.add_argument("--verifier_gpu_memory_utilization", type=float, default=0.35)
    parser.add_argument("--verifier_max_num_seqs", type=int, default=8)
    parser.add_argument("--verifier_max_num_batched_tokens", type=int, default=2048)
    parser.add_argument("--verifier_dtype", default="bfloat16")
    parser.add_argument("--planner_service_devices", default="0,1")
    parser.add_argument("--planner_service_tp", type=int, default=2)
    parser.add_argument("--planner_service_max_model_len", type=int, default=16384)
    parser.add_argument("--planner_gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--planner_max_num_seqs", type=int, default=32)
    parser.add_argument("--planner_max_num_batched_tokens", type=int, default=8192)
    parser.add_argument("--planner_dtype", default="bfloat16")
    parser.add_argument("--solver_service_devices", default="0,1")
    parser.add_argument("--solver_service_tp", type=int, default=2)
    parser.add_argument("--solver_service_max_model_len", type=int, default=16384)
    parser.add_argument("--solver_gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--solver_max_num_seqs", type=int, default=32)
    parser.add_argument("--solver_max_num_batched_tokens", type=int, default=8192)
    parser.add_argument("--solver_dtype", default="bfloat16")
    parser.add_argument("--merger_service_devices", default="0,1")
    parser.add_argument("--merger_service_tp", type=int, default=2)
    parser.add_argument("--merger_service_max_model_len", type=int, default=16384)
    parser.add_argument("--merger_gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--merger_max_num_seqs", type=int, default=32)
    parser.add_argument("--merger_max_num_batched_tokens", type=int, default=8192)
    parser.add_argument("--merger_dtype", default="bfloat16")
    parser.add_argument("--output_root", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary_file", default="outputs/five_round_summary.json")
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    env = build_env(cuda_visible_devices="0,1")

    run_command(
        [
            sys.executable,
            "-m",
            "project.data_tools.normalize_planner_data",
            "--input_roots",
            args.planner_input_roots,
            "--output_file",
            args.planner_problems_file,
        ],
        env=env,
    )
    run_command(
        [
            sys.executable,
            "-m",
            "project.data_tools.build_planner_rl_parquet",
            "--input_file",
            args.planner_problems_file,
            "--output_file",
            args.planner_rl_file,
        ],
        env=env,
    )

    if args.verifier_init_checkpoint:
        verifier_checkpoint = args.verifier_init_checkpoint
        verifier_train_jsonl = args.verifier_train_jsonl or "data/processed/verifier_bootstrap.jsonl"
    else:
        run_command(
            [
                sys.executable,
                "-m",
                "project.pipeline.round0_train_verifier",
                "--model_path",
                args.base_model_path,
                "--verifier_input_roots",
                args.verifier_input_roots,
                "--verifier_train_devices",
                args.verifier_train_devices,
                "--output_summary",
                f"{args.output_root}/round_0/round0_summary.json",
            ],
            env=env,
        )
        round0_summary = json.loads(Path(f"{args.output_root}/round_0/round0_summary.json").read_text(encoding="utf-8"))
        verifier_checkpoint = round0_summary["verifier_output_dir"]
        verifier_train_jsonl = round0_summary["bootstrap_jsonl"]

    planner_checkpoint = args.planner_init_checkpoint
    all_summaries: list[dict[str, str]] = []
    for round_id in range(1, args.round_count + 1):
        run_command(
            [
                sys.executable,
                "-m",
                "project.pipeline.run_one_round",
                "--round_id",
                str(round_id),
                "--base_model_path",
                args.base_model_path,
                "--solver_model_path",
                args.solver_model_path,
                "--solver_strategy",
                args.solver_strategy,
                "--planner_checkpoint",
                planner_checkpoint,
                "--verifier_checkpoint",
                verifier_checkpoint,
                "--planner_rl_file",
                args.planner_rl_file,
                "--planner_problems_file",
                args.planner_problems_file,
                "--verifier_train_jsonl",
                verifier_train_jsonl,
                "--output_root",
                args.output_root,
                "--rl_train_samples",
                str(args.rl_train_samples),
                "--refresh_problem_count",
                str(args.refresh_problem_count),
                "--planner_rollout_candidates",
                str(args.planner_rollout_candidates),
                "--planner_grpo_group_size",
                str(args.planner_grpo_group_size),
                "--verifier_train_devices",
                args.verifier_train_devices,
                "--verifier_service_devices",
                args.verifier_service_devices,
                "--verifier_service_tp",
                str(args.verifier_service_tp),
                "--verifier_service_max_model_len",
                str(args.verifier_service_max_model_len),
                "--verifier_gpu_memory_utilization",
                str(args.verifier_gpu_memory_utilization),
                "--verifier_max_num_seqs",
                str(args.verifier_max_num_seqs),
                "--verifier_max_num_batched_tokens",
                str(args.verifier_max_num_batched_tokens),
                "--verifier_dtype",
                args.verifier_dtype,
                "--planner_service_devices",
                args.planner_service_devices,
                "--planner_service_tp",
                str(args.planner_service_tp),
                "--planner_service_max_model_len",
                str(args.planner_service_max_model_len),
                "--planner_gpu_memory_utilization",
                str(args.planner_gpu_memory_utilization),
                "--planner_max_num_seqs",
                str(args.planner_max_num_seqs),
                "--planner_max_num_batched_tokens",
                str(args.planner_max_num_batched_tokens),
                "--planner_dtype",
                args.planner_dtype,
                "--solver_service_devices",
                args.solver_service_devices,
                "--solver_service_tp",
                str(args.solver_service_tp),
                "--solver_service_max_model_len",
                str(args.solver_service_max_model_len),
                "--solver_gpu_memory_utilization",
                str(args.solver_gpu_memory_utilization),
                "--solver_max_num_seqs",
                str(args.solver_max_num_seqs),
                "--solver_max_num_batched_tokens",
                str(args.solver_max_num_batched_tokens),
                "--solver_dtype",
                args.solver_dtype,
                "--merger_service_devices",
                args.merger_service_devices,
                "--merger_service_tp",
                str(args.merger_service_tp),
                "--merger_service_max_model_len",
                str(args.merger_service_max_model_len),
                "--merger_gpu_memory_utilization",
                str(args.merger_gpu_memory_utilization),
                "--merger_max_num_seqs",
                str(args.merger_max_num_seqs),
                "--merger_max_num_batched_tokens",
                str(args.merger_max_num_batched_tokens),
                "--merger_dtype",
                args.merger_dtype,
                "--seed",
                str(args.seed),
            ],
            env=env,
        )
        round_summary_path = Path(args.output_root) / f"round_{round_id}" / "round_summary.json"
        round_summary = json.loads(round_summary_path.read_text(encoding="utf-8"))
        all_summaries.append(round_summary)
        planner_checkpoint = round_summary["planner_checkpoint"]
        verifier_checkpoint = round_summary["verifier_checkpoint"]
        verifier_train_jsonl = round_summary["verifier_train_jsonl"]

    Path(args.summary_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_file).write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Finished %d rounds. Summary written to %s", args.round_count, args.summary_file)


if __name__ == "__main__":
    main()
