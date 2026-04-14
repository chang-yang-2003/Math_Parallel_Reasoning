from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.pipeline.round0_train_verifier")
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
    parser = argparse.ArgumentParser(description="Run Round 0 verifier normalization, SFT training, and evaluation.")
    parser.add_argument("--model_path", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument(
        "--verifier_input_roots",
        required=True,
        help="Raw verifier bootstrap input roots, e.g. verifier/data or a specific verifier jsonl file.",
    )
    parser.add_argument("--bootstrap_jsonl", default="data/processed/verifier_bootstrap.jsonl")
    parser.add_argument("--train_parquet", default="data/processed/verifier_train.parquet")
    parser.add_argument("--val_parquet", default="data/processed/verifier_val.parquet")
    parser.add_argument("--verifier_output_dir", default="verifier/checkpoints/round0_verifier")
    parser.add_argument("--eval_json", default="verifier/eval/round0_metrics.json")
    parser.add_argument("--eval_md", default="verifier/eval/round0_metrics.md")
    parser.add_argument("--max_length", type=int, default=3072)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--verifier_train_devices", default="0")
    parser.add_argument("--output_summary", default="outputs/round_0/round0_summary.json")
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    env = build_env(cuda_visible_devices=args.verifier_train_devices)

    run_command(
        [
            sys.executable,
            "-m",
            "project.data_tools.normalize_verifier_data",
            "--input_roots",
            args.verifier_input_roots,
            "--output_file",
            args.bootstrap_jsonl,
        ],
        env=env,
    )
    run_command(
        [
            sys.executable,
            "-m",
            "project.verifier.build_verifier_sft_dataset",
            "--input_file",
            args.bootstrap_jsonl,
            "--train_output",
            args.train_parquet,
            "--val_output",
            args.val_parquet,
        ],
        env=env,
    )
    run_command(
        [
            sys.executable,
            "-m",
            "project.verifier.train_verifier_sft",
            "--model_path",
            args.model_path,
            "--train_file",
            args.train_parquet,
            "--val_file",
            args.val_parquet,
            "--output_dir",
            args.verifier_output_dir,
            "--max_length",
            str(args.max_length),
            "--epochs",
            str(args.epochs),
            "--learning_rate",
            str(args.learning_rate),
            "--lora_rank",
            str(args.lora_rank),
            "--lora_alpha",
            str(args.lora_alpha),
            "--micro_batch_size",
            str(args.micro_batch_size),
            "--grad_accum_steps",
            str(args.grad_accum_steps),
        ],
        env=env,
    )
    run_command(
        [
            sys.executable,
            "-m",
            "project.verifier.eval_verifier",
            "--val_file",
            args.val_parquet,
            "--mode",
            "local",
            "--model_path",
            args.model_path,
            "--adapter_path",
            args.verifier_output_dir,
            "--output_json",
            args.eval_json,
            "--output_md",
            args.eval_md,
        ],
        env=env,
    )

    summary = {
        "verifier_input_roots": args.verifier_input_roots,
        "bootstrap_jsonl": args.bootstrap_jsonl,
        "train_parquet": args.train_parquet,
        "val_parquet": args.val_parquet,
        "verifier_output_dir": args.verifier_output_dir,
        "eval_json": args.eval_json,
        "eval_md": args.eval_md,
        "verifier_train_devices": args.verifier_train_devices,
    }
    Path(args.output_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Round 0 complete. Summary written to %s", args.output_summary)


if __name__ == "__main__":
    main()
