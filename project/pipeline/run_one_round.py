from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from project.utils.io_utils import read_jsonl, wait_for_http_ready, write_jsonl
from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.pipeline.run_one_round")
REPO_ROOT = Path(__file__).resolve().parents[2]


class ManagedService:
    def __init__(self, name: str, cmd: list[str], env: dict[str, str], health_url: str, log_file: str) -> None:
        self.name = name
        self.cmd = cmd
        self.env = env
        self.health_url = health_url
        self.log_file = log_file
        self.process: subprocess.Popen | None = None
        self.log_handle = None

    def __enter__(self) -> "ManagedService":
        Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = open(self.log_file, "w", encoding="utf-8")
        self.process = subprocess.Popen(self.cmd, cwd=REPO_ROOT, env=self.env, stdout=self.log_handle, stderr=subprocess.STDOUT)
        wait_for_http_ready(self.health_url, timeout_s=300.0, interval_s=3.0)
        LOGGER.info("Service %s is ready at %s", self.name, self.health_url)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.log_handle is not None:
            self.log_handle.close()


def build_env(cuda_visible_devices: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
    return env


def run_command(cmd: list[str], env: dict[str, str] | None = None) -> None:
    LOGGER.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env, cwd=REPO_ROOT)


def sample_parquet(input_file: str, output_file: str, sample_size: int, seed: int) -> None:
    frame = pd.read_parquet(input_file)
    if sample_size < len(frame):
        frame = frame.sample(n=sample_size, random_state=seed)
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_file, index=False)


def sample_jsonl(input_file: str, output_file: str, sample_size: int, seed: int) -> None:
    rows = read_jsonl(input_file)
    rng = random.Random(seed)
    rng.shuffle(rows)
    write_jsonl(output_file, rows[: min(sample_size, len(rows))])


def build_verifier_infer_inputs(candidates_file: str, output_file: str) -> None:
    rows = read_jsonl(candidates_file)
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        planner_graph = row.get("planner_graph")
        if not isinstance(planner_graph, dict):
            continue
        output_rows.append(
            {
                "problem_id": row["problem_id"],
                "candidate_id": row["candidate_id"],
                "original_problem": row["original_problem"],
                "candidate_plan": planner_graph,
            }
        )
    write_jsonl(output_file, output_rows)


@contextmanager
def start_vllm_service(
    *,
    name: str,
    script_path: str,
    log_file: str,
    port: int,
    extra_env: dict[str, str],
) -> Iterator[ManagedService]:
    env = {**build_env(extra_env.get("CUDA_VISIBLE_DEVICES")), **extra_env}
    with ManagedService(
        name=name,
        cmd=["bash", script_path],
        env=env,
        health_url=f"http://127.0.0.1:{port}/health",
        log_file=log_file,
    ) as service:
        yield service


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one full verifier-planner round.")
    parser.add_argument("--round_id", type=int, required=True)
    parser.add_argument("--base_model_path", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument("--solver_model_path", default="/root/autodl-tmp/models/Qwen3-4B-Thinking-2507")
    parser.add_argument("--solver_strategy", choices=["thinking", "instruct_legacy"], default="thinking")
    parser.add_argument("--planner_checkpoint", required=True)
    parser.add_argument("--verifier_checkpoint", required=True)
    parser.add_argument("--planner_rl_file", default="data/processed/planner_rl.parquet")
    parser.add_argument("--planner_problems_file", default="data/processed/planner_problems.jsonl")
    parser.add_argument("--verifier_train_jsonl", required=True)
    parser.add_argument("--verifier_train_parquet", default=None)
    parser.add_argument("--verifier_val_parquet", default=None)
    parser.add_argument("--output_root", default="outputs")
    parser.add_argument("--rl_train_samples", type=int, default=1000)
    parser.add_argument("--refresh_problem_count", type=int, default=256)
    parser.add_argument("--planner_rollout_candidates", type=int, default=4)
    parser.add_argument("--planner_grpo_group_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verifier_service_devices", default="2,3")
    parser.add_argument("--verifier_train_devices", default="0")
    parser.add_argument("--planner_rl_train_devices", default="0,1")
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
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    env_train = build_env(args.planner_rl_train_devices)

    round_root = Path(args.output_root) / f"round_{args.round_id}"
    runtime_dir = round_root / "runtime"
    logs_dir = round_root / "logs"
    metrics_dir = round_root / "metrics"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rl_subset_file = str(runtime_dir / "planner_rl_subset.parquet")
    refresh_subset_file = str(runtime_dir / "refresh_problems.jsonl")
    sample_parquet(args.planner_rl_file, rl_subset_file, args.rl_train_samples, args.seed + args.round_id)
    sample_jsonl(args.planner_problems_file, refresh_subset_file, args.refresh_problem_count, args.seed + args.round_id)

    planner_output_dir = str(runtime_dir / "planner_checkpoint")
    final_planner_checkpoint = f"{planner_output_dir}/final_adapter"
    verifier_output_dir = str(runtime_dir / "verifier_checkpoint")
    merged_verifier_jsonl = str(runtime_dir / f"verifier_train_round{args.round_id}.jsonl")
    refresh_jsonl = str(runtime_dir / "refresh_verifier.jsonl")
    refresh_pairs_jsonl = str(runtime_dir / "refresh_pairs.jsonl")
    refresh_summary_json = str(metrics_dir / "refresh_summary.json")
    verifier_train_parquet = args.verifier_train_parquet or str(runtime_dir / "verifier_train.parquet")
    verifier_val_parquet = args.verifier_val_parquet or str(runtime_dir / "verifier_val.parquet")
    verifier_eval_json = str(metrics_dir / "verifier_eval.json")
    verifier_eval_md = str(metrics_dir / "verifier_eval.md")

    planner_candidates_file = str(runtime_dir / "refresh_candidates.jsonl")
    solver_inputs_file = str(runtime_dir / "solver_inputs.jsonl")
    merger_inputs_file = str(runtime_dir / "merger_inputs.jsonl")
    hard_checks_file = str(runtime_dir / "planner_hard_checks.jsonl")
    solver_results_file = str(runtime_dir / "branch_results.jsonl")
    merger_results_file = str(runtime_dir / "final_results.jsonl")
    verifier_infer_inputs_file = str(runtime_dir / "verifier_infer_inputs.jsonl")
    verifier_outputs_file = str(runtime_dir / "verifier_outputs.jsonl")

    verifier_service_env = {
        "CUDA_VISIBLE_DEVICES": args.verifier_service_devices,
        "BASE_MODEL_PATH": args.base_model_path,
        "LORA_PATH": args.verifier_checkpoint,
        "PORT": "8101",
        "TENSOR_PARALLEL_SIZE": str(args.verifier_service_tp),
        "MAX_MODEL_LEN": str(args.verifier_service_max_model_len),
        "GPU_MEMORY_UTILIZATION": str(args.verifier_gpu_memory_utilization),
        "MAX_NUM_SEQS": str(args.verifier_max_num_seqs),
        "MAX_NUM_BATCHED_TOKENS": str(args.verifier_max_num_batched_tokens),
        "DTYPE": args.verifier_dtype,
        "SERVED_MODEL_NAME": "verifier",
    }

    with start_vllm_service(
        name="verifier",
        script_path="project/verifier/serve_verifier_vllm.sh",
        log_file=str(logs_dir / "verifier_service.log"),
        port=8101,
        extra_env=verifier_service_env,
    ):
        rl_env = {**env_train, "VERIFIER_API_BASE": "http://127.0.0.1:8101/v1", "VERIFIER_MODEL_NAME": "verifier"}
        run_command(
            ["bash", "project/rl/run_planner_grpo_round.sh"],
            env={
                **rl_env,
                "ROUND_ID": str(args.round_id),
                "BASE_MODEL_PATH": args.base_model_path,
                "INIT_LORA_PATH": args.planner_checkpoint,
                "TRAIN_FILE": rl_subset_file,
                "VAL_FILE": rl_subset_file,
                "OUTPUT_DIR": planner_output_dir,
                "FINAL_CHECKPOINT_DIR": final_planner_checkpoint,
                "GROUP_SIZE": str(args.planner_grpo_group_size),
                "TRAIN_SAMPLES": str(args.rl_train_samples),
                "CUDA_VISIBLE_DEVICES": args.planner_rl_train_devices,
            },
        )

        with start_vllm_service(
            name="planner",
            script_path="project/planner/serve_planner_vllm.sh",
            log_file=str(logs_dir / "planner_service.log"),
            port=8100,
            extra_env={
                "CUDA_VISIBLE_DEVICES": args.planner_service_devices,
                "BASE_MODEL_PATH": args.base_model_path,
                "LORA_PATH": final_planner_checkpoint,
                "PORT": "8100",
                "TENSOR_PARALLEL_SIZE": str(args.planner_service_tp),
                "MAX_MODEL_LEN": str(args.planner_service_max_model_len),
                "GPU_MEMORY_UTILIZATION": str(args.planner_gpu_memory_utilization),
                "MAX_NUM_SEQS": str(args.planner_max_num_seqs),
                "MAX_NUM_BATCHED_TOKENS": str(args.planner_max_num_batched_tokens),
                "DTYPE": args.planner_dtype,
                "SERVED_MODEL_NAME": "planner",
            },
        ):
            run_command(
                [
                    sys.executable,
                    "-m",
                    "project.rollout.rollout_planner_candidates_vllm",
                    "--input_file",
                    refresh_subset_file,
                    "--output_file",
                    planner_candidates_file,
                    "--api_base",
                    "http://127.0.0.1:8100/v1",
                    "--served_model_name",
                    "planner",
                    "--num_candidates",
                    str(args.planner_rollout_candidates),
                    "--num_problems",
                    str(args.refresh_problem_count),
                ],
                env=env_train,
            )

        run_command(
            [
                sys.executable,
                "-m",
                "project.rollout.build_refresh_inputs",
                "--candidates_file",
                planner_candidates_file,
                "--solver_output_file",
                solver_inputs_file,
                "--merger_output_file",
                merger_inputs_file,
                "--checks_output_file",
                hard_checks_file,
            ],
            env=env_train,
        )

        with start_vllm_service(
            name="solver",
            script_path="project/executors/serve_solver_vllm.sh",
            log_file=str(logs_dir / "solver_service.log"),
            port=8102,
            extra_env={
                "CUDA_VISIBLE_DEVICES": args.solver_service_devices,
                "SOLVER_MODEL_PATH": args.solver_model_path,
                "REASONING_PARSER": "deepseek_r1" if args.solver_strategy == "thinking" else "",
                "PORT": "8102",
                "TENSOR_PARALLEL_SIZE": str(args.solver_service_tp),
                "MAX_MODEL_LEN": str(args.solver_service_max_model_len),
                "GPU_MEMORY_UTILIZATION": str(args.solver_gpu_memory_utilization),
                "MAX_NUM_SEQS": str(args.solver_max_num_seqs),
                "MAX_NUM_BATCHED_TOKENS": str(args.solver_max_num_batched_tokens),
                "DTYPE": args.solver_dtype,
                "SERVED_MODEL_NAME": "solver",
            },
        ):
            run_command(
                [
                    sys.executable,
                    "-m",
                    "project.executors.run_solver_batch",
                    "--input_file",
                    solver_inputs_file,
                    "--output_file",
                    solver_results_file,
                    "--api_base",
                    "http://127.0.0.1:8102/v1",
                    "--served_model_name",
                    "solver",
                ],
                env={**env_train, "SOLVER_STRATEGY": args.solver_strategy},
            )

        with start_vllm_service(
            name="merger",
            script_path="project/executors/serve_merger_vllm.sh",
            log_file=str(logs_dir / "merger_service.log"),
            port=8103,
            extra_env={
                "CUDA_VISIBLE_DEVICES": args.merger_service_devices,
                "MODEL_PATH": args.base_model_path,
                "PORT": "8103",
                "TENSOR_PARALLEL_SIZE": str(args.merger_service_tp),
                "MAX_MODEL_LEN": str(args.merger_service_max_model_len),
                "GPU_MEMORY_UTILIZATION": str(args.merger_gpu_memory_utilization),
                "MAX_NUM_SEQS": str(args.merger_max_num_seqs),
                "MAX_NUM_BATCHED_TOKENS": str(args.merger_max_num_batched_tokens),
                "DTYPE": args.merger_dtype,
                "SERVED_MODEL_NAME": "merger",
            },
        ):
            run_command(
                [
                    sys.executable,
                    "-m",
                    "project.executors.run_merger_batch",
                    "--merger_inputs_file",
                    merger_inputs_file,
                    "--branch_results_file",
                    solver_results_file,
                    "--output_file",
                    merger_results_file,
                    "--api_base",
                    "http://127.0.0.1:8103/v1",
                    "--served_model_name",
                    "merger",
                    "--compute_leave_one_out",
                ],
                env=env_train,
            )

        build_verifier_infer_inputs(planner_candidates_file, verifier_infer_inputs_file)
        run_command(
            [
                sys.executable,
                "-m",
                "project.verifier.infer_verifier",
                "--mode",
                "server",
                "--api_base",
                "http://127.0.0.1:8101/v1",
                "--served_model_name",
                "verifier",
                "--input_file",
                verifier_infer_inputs_file,
                "--output_file",
                verifier_outputs_file,
            ],
            env=env_train,
        )
        run_command(
            [
                sys.executable,
                "-m",
                "project.rollout.collect_refresh_buckets",
                "--candidates_file",
                planner_candidates_file,
                "--verifier_outputs_file",
                verifier_outputs_file,
                "--branch_results_file",
                solver_results_file,
                "--final_results_file",
                merger_results_file,
                "--output_refresh_file",
                refresh_jsonl,
                "--output_pairwise_file",
                refresh_pairs_jsonl,
                "--output_summary_file",
                refresh_summary_json,
            ],
            env=env_train,
        )

    run_command(
        [
            sys.executable,
            "-m",
            "project.data_tools.merge_refresh_data",
            "--bootstrap_file",
            args.verifier_train_jsonl,
            "--refresh_file",
            refresh_jsonl,
            "--refresh_pairwise_file",
            refresh_pairs_jsonl,
            "--output_file",
            merged_verifier_jsonl,
            "--output_pairwise_file",
            refresh_pairs_jsonl,
        ],
        env=env_train,
    )
    run_command(
        [
            sys.executable,
            "-m",
            "project.verifier.build_verifier_sft_dataset",
            "--input_file",
            merged_verifier_jsonl,
            "--train_output",
            verifier_train_parquet,
            "--val_output",
            verifier_val_parquet,
        ],
        env=env_train,
    )
    train_cmd = [
        sys.executable,
        "-m",
        "project.verifier.train_verifier_sft",
        "--model_path",
        args.base_model_path,
        "--train_file",
        verifier_train_parquet,
        "--val_file",
        verifier_val_parquet,
        "--pairwise_file",
        refresh_pairs_jsonl,
        "--output_dir",
        verifier_output_dir,
    ]
    if args.verifier_checkpoint:
        train_cmd.extend(["--resume_adapter_path", args.verifier_checkpoint])
        scalar_head_path = Path(args.verifier_checkpoint) / "verifier_scalar_head.pt"
        if scalar_head_path.exists():
            train_cmd.extend(["--resume_head_path", str(scalar_head_path)])
    env_verifier_train = build_env(args.verifier_train_devices)
    run_command(train_cmd, env=env_verifier_train)
    run_command(
        [
            sys.executable,
            "-m",
            "project.verifier.eval_verifier",
            "--val_file",
            verifier_val_parquet,
            "--mode",
            "local",
            "--model_path",
            args.base_model_path,
            "--adapter_path",
            verifier_output_dir,
            "--output_json",
            verifier_eval_json,
            "--output_md",
            verifier_eval_md,
        ],
        env=env_verifier_train,
    )
    run_command(
        [
            sys.executable,
            "-m",
            "project.pipeline.save_round_artifacts",
            "--round_id",
            str(args.round_id),
            "--planner_src",
            final_planner_checkpoint,
            "--verifier_src",
            verifier_output_dir,
            "--metrics_files",
            ",".join([refresh_summary_json, verifier_eval_json, verifier_eval_md]),
            "--log_files",
            ",".join(
                [
                    str(logs_dir / "verifier_service.log"),
                    str(logs_dir / "planner_service.log"),
                    str(logs_dir / "solver_service.log"),
                    str(logs_dir / "merger_service.log"),
                ]
            ),
            "--output_root",
            args.output_root,
        ],
        env=env_train,
    )

    round_summary = {
        "round_id": args.round_id,
        "planner_checkpoint": final_planner_checkpoint,
        "verifier_checkpoint": verifier_output_dir,
        "verifier_train_jsonl": merged_verifier_jsonl,
        "refresh_jsonl": refresh_jsonl,
        "refresh_pairs_jsonl": refresh_pairs_jsonl,
        "refresh_summary_json": refresh_summary_json,
        "verifier_eval_json": verifier_eval_json,
    }
    round_summary_file = round_root / "round_summary.json"
    round_summary_file.write_text(json.dumps(round_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Round %d completed. Summary written to %s", args.round_id, round_summary_file)


if __name__ == "__main__":
    main()
