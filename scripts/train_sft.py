#!/usr/bin/env python3
"""
TRL SFT trainer for Qwen3-4B math graph planner.

Usage:
    python3 scripts/train_sft.py [options]

All hyperparameters can be overridden via CLI args.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="Qwen/Qwen3-4B")
    parser.add_argument("--train_file", default="./data/trl_sft/train.parquet")
    parser.add_argument("--val_file", default="./data/trl_sft/val.parquet")
    parser.add_argument("--output_dir", default="./checkpoints/qwen3_4b_graph_planner_lora")
    parser.add_argument("--max_length", type=int, default=3072)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=100)
    parser.add_argument("--max_steps", type=int, default=-1, help="Override total steps (for smoke test)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume_from_checkpoint", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 50)
    print(" TRL SFT: Graph Planner")
    print("=" * 50)
    for k, v in vars(args).items():
        print(f"  {k}={v}")
    print()

    # Load dataset (conversational format: each row has a 'messages' column)
    dataset = load_dataset(
        "parquet",
        data_files={"train": args.train_file, "validation": args.val_file},
    )
    print(f"train size: {len(dataset['train'])}, val size: {len(dataset['validation'])}")

    # LoRA config
    peft_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        target_modules="all-linear",
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # SFT config
    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch_size,
        per_device_eval_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=True,
        max_length=args.max_length,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_strategy="steps",
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_total_limit=2,
        report_to="none",  # disable wandb by default
        seed=args.seed,
        dataset_kwargs={"skip_prepare_dataset": False},
        remove_unused_columns=True,
    )

    # Init trainer (will auto-detect conversational format from 'messages' column)
    trainer = SFTTrainer(
        model=args.model_name,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
    )

    # Train
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Save final LoRA adapter
    trainer.save_model(args.output_dir)
    print(f"LoRA adapter saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
