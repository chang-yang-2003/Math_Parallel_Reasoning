from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a JSON record of the VeRL GRPO run configuration.")
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--round_id", type=int, required=True)
    parser.add_argument("--base_model_path", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument("--init_lora_path", default=None)
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--val_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--train_samples", type=int, default=1000)
    parser.add_argument("--max_prompt_length", type=int, default=2048)
    parser.add_argument("--max_response_length", type=int, default=1024)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--ppo_mini_batch_size", type=int, default=64)
    parser.add_argument("--ppo_micro_batch_size_per_gpu", type=int, default=1)
    parser.add_argument("--rollout_log_prob_micro_batch_size_per_gpu", type=int, default=1)
    parser.add_argument("--ref_log_prob_micro_batch_size_per_gpu", type=int, default=1)
    parser.add_argument("--ppo_epochs", type=int, default=1)
    parser.add_argument("--kl_loss_coef", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.72)
    parser.add_argument("--max_num_seqs", type=int, default=64)
    parser.add_argument("--max_num_batched_tokens", type=int, default=8192)
    parser.add_argument("--save_freq", type=int, default=5)
    parser.add_argument("--total_epochs", type=int, default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = vars(args)
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

