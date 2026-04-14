from __future__ import annotations

import argparse
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from project.utils.logging_utils import get_logger, setup_logging
from project.verifier.build_verifier_sft_dataset import VERIFIER_SYSTEM_PROMPT, build_user_content


LOGGER = get_logger("project.verifier.train_verifier_sft")


def build_training_arguments(args) -> TrainingArguments:
    kwargs = {
        "output_dir": args.output_dir,
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.micro_batch_size,
        "per_device_eval_batch_size": args.micro_batch_size,
        "gradient_accumulation_steps": args.grad_accum_steps,
        "logging_steps": args.logging_steps,
        "eval_steps": args.eval_steps,
        # We save only the final LoRA adapter/scalar head via save_model_artifacts().
        # Trainer's default checkpoint path tries to serialize the full wrapped model,
        # which breaks on tied weights with safetensors and is unnecessary here.
        "save_strategy": "no",
        "bf16": args.dtype == "bfloat16",
        "fp16": args.dtype == "float16",
        "report_to": [],
        "remove_unused_columns": False,
        "seed": args.seed,
        "dataloader_num_workers": 0,
        "ddp_find_unused_parameters": False,
        "gradient_checkpointing": True,
    }
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = "steps"
    elif "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "steps"
    else:
        LOGGER.warning("TrainingArguments has neither evaluation_strategy nor eval_strategy; evaluation scheduling is disabled.")
    return TrainingArguments(**kwargs)


def unwrap_training_model(model: nn.Module) -> nn.Module:
    unwrapped = model
    while hasattr(unwrapped, "module"):
        unwrapped = unwrapped.module
    return unwrapped


def module_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def load_optional_peft():
    try:
        from peft import LoraConfig, PeftModel, get_peft_model
    except ImportError as exc:  # pragma: no cover - depends on server env
        raise RuntimeError("LoRA training requires peft. Install it in the server environment before running.") from exc
    return LoraConfig, PeftModel, get_peft_model


def apply_chat_template_ids(tokenizer, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
    result = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt)
    if isinstance(result, list):
        return list(result)
    if hasattr(result, "tolist"):
        return list(result.tolist())
    if hasattr(result, "input_ids"):
        value = result["input_ids"]
        return value if isinstance(value, list) else list(value.tolist())
    raise TypeError(f"Unsupported chat template result type: {type(result)!r}")


class VerifierSFTDataset(Dataset):
    def __init__(self, parquet_file: str, tokenizer, max_length: int) -> None:
        self.rows = pd.read_parquet(parquet_file).to_dict(orient="records")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        messages = row["messages"]
        prompt_ids = apply_chat_template_ids(self.tokenizer, messages[:-1], add_generation_prompt=True)
        full_ids = apply_chat_template_ids(self.tokenizer, messages, add_generation_prompt=False)
        full_ids = full_ids[: self.max_length]
        prompt_ids = prompt_ids[: min(len(prompt_ids), len(full_ids))]
        labels = full_ids.copy()
        for label_index in range(min(len(prompt_ids), len(labels))):
            labels[label_index] = -100
        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
            "prompt_input_ids": prompt_ids[: self.max_length],
            "prompt_attention_mask": [1] * min(len(prompt_ids), self.max_length),
            "scalar_targets": float(row.get("scalar_target", 0.0)),
        }


class PairwiseVerifierDataset(Dataset):
    def __init__(self, pairwise_file: str, tokenizer, max_length: int) -> None:
        with open(pairwise_file, "r", encoding="utf-8") as handle:
            self.rows = [json.loads(line) for line in handle if line.strip()]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def _encode_prompt(self, original_problem: str, candidate_plan: dict[str, Any], hidden_rubric: dict[str, Any] | None) -> tuple[list[int], list[int]]:
        user_payload = {
            "original_problem": original_problem,
            "candidate_plan": candidate_plan,
            "hidden_rubric": hidden_rubric,
        }
        user_content = build_user_content(user_payload, include_hidden_rubric=False)
        messages = [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt_ids = apply_chat_template_ids(self.tokenizer, messages, add_generation_prompt=True)[: self.max_length]
        return prompt_ids, [1] * len(prompt_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        chosen_ids, chosen_mask = self._encode_prompt(
            row["original_problem"],
            row["chosen_candidate_plan"],
            row.get("hidden_rubric"),
        )
        rejected_ids, rejected_mask = self._encode_prompt(
            row["original_problem"],
            row["rejected_candidate_plan"],
            row.get("hidden_rubric"),
        )
        return {
            "chosen_input_ids": chosen_ids,
            "chosen_attention_mask": chosen_mask,
            "rejected_input_ids": rejected_ids,
            "rejected_attention_mask": rejected_mask,
        }


@dataclass
class SFTBatchCollator:
    tokenizer: Any

    def _pad_sequences(self, sequences: list[list[int]], pad_value: int) -> torch.Tensor:
        max_len = max(len(sequence) for sequence in sequences)
        padded = [sequence + [pad_value] * (max_len - len(sequence)) for sequence in sequences]
        return torch.tensor(padded, dtype=torch.long)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self._pad_sequences([item["input_ids"] for item in batch], self.tokenizer.pad_token_id),
            "attention_mask": self._pad_sequences([item["attention_mask"] for item in batch], 0),
            "labels": self._pad_sequences([item["labels"] for item in batch], -100),
            "prompt_input_ids": self._pad_sequences([item["prompt_input_ids"] for item in batch], self.tokenizer.pad_token_id),
            "prompt_attention_mask": self._pad_sequences([item["prompt_attention_mask"] for item in batch], 0),
            "scalar_targets": torch.tensor([item["scalar_targets"] for item in batch], dtype=torch.float32),
        }


@dataclass
class PairwiseBatchCollator:
    tokenizer: Any

    def _pad_sequences(self, sequences: list[list[int]], pad_value: int) -> torch.Tensor:
        max_len = max(len(sequence) for sequence in sequences)
        padded = [sequence + [pad_value] * (max_len - len(sequence)) for sequence in sequences]
        return torch.tensor(padded, dtype=torch.long)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return {
            "chosen_input_ids": self._pad_sequences([item["chosen_input_ids"] for item in batch], self.tokenizer.pad_token_id),
            "chosen_attention_mask": self._pad_sequences([item["chosen_attention_mask"] for item in batch], 0),
            "rejected_input_ids": self._pad_sequences([item["rejected_input_ids"] for item in batch], self.tokenizer.pad_token_id),
            "rejected_attention_mask": self._pad_sequences([item["rejected_attention_mask"] for item in batch], 0),
        }


class VerifierTrainingModel(nn.Module):
    def __init__(self, lm_model) -> None:
        super().__init__()
        self.lm_model = lm_model
        hidden_size = getattr(lm_model.config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = lm_model.get_input_embeddings().embedding_dim
        self.scalar_head = nn.Linear(hidden_size, 1)

    def forward(self, **kwargs):
        return self.lm_model(**kwargs)

    def gradient_checkpointing_enable(self, *args, **kwargs):
        if hasattr(self.lm_model, "gradient_checkpointing_enable"):
            return self.lm_model.gradient_checkpointing_enable(*args, **kwargs)
        return None

    def gradient_checkpointing_disable(self):
        if hasattr(self.lm_model, "gradient_checkpointing_disable"):
            return self.lm_model.gradient_checkpointing_disable()
        return None

    def score_prompt(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.lm_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden = outputs.hidden_states[-1]
        last_indices = attention_mask.sum(dim=1).clamp(min=1) - 1
        pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_indices]
        pooled = pooled.to(self.scalar_head.weight.dtype)
        return torch.sigmoid(self.scalar_head(pooled)).squeeze(-1)


class VerifierTrainer(Trainer):
    def __init__(
        self,
        *args,
        pairwise_dataset: PairwiseVerifierDataset | None = None,
        pairwise_collator: PairwiseBatchCollator | None = None,
        pairwise_batch_size: int = 2,
        regression_weight: float = 0.2,
        ranking_weight: float = 0.2,
        ranking_beta: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.regression_weight = regression_weight
        self.ranking_weight = ranking_weight
        self.ranking_beta = ranking_beta
        self.pairwise_dataset = pairwise_dataset
        self.pairwise_collator = pairwise_collator
        self.pairwise_batch_size = pairwise_batch_size
        self._pairwise_loader: DataLoader | None = None
        self._pairwise_iter = None

    def _get_pairwise_batch(self) -> dict[str, torch.Tensor] | None:
        if self.pairwise_dataset is None or self.pairwise_collator is None or len(self.pairwise_dataset) == 0:
            return None
        if self._pairwise_loader is None:
            self._pairwise_loader = DataLoader(
                self.pairwise_dataset,
                batch_size=self.pairwise_batch_size,
                shuffle=True,
                collate_fn=self.pairwise_collator,
            )
            self._pairwise_iter = iter(self._pairwise_loader)
        try:
            batch = next(self._pairwise_iter)
        except StopIteration:
            self._pairwise_iter = iter(self._pairwise_loader)
            batch = next(self._pairwise_iter)
        training_model = unwrap_training_model(self.model)
        device = module_device(training_model)
        return {key: value.to(device) for key, value in batch.items()}

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        training_model = unwrap_training_model(model)
        scalar_targets = inputs.pop("scalar_targets")
        prompt_input_ids = inputs.pop("prompt_input_ids")
        prompt_attention_mask = inputs.pop("prompt_attention_mask")
        outputs = training_model.lm_model(**inputs)
        loss = outputs.loss

        if self.regression_weight > 0:
            pred_scores = training_model.score_prompt(prompt_input_ids, prompt_attention_mask)
            regression_loss = F.mse_loss(pred_scores.float(), scalar_targets.float())
            loss = loss + self.regression_weight * regression_loss

        if self.ranking_weight > 0:
            pairwise_batch = self._get_pairwise_batch()
            if pairwise_batch is not None:
                chosen_scores = training_model.score_prompt(pairwise_batch["chosen_input_ids"], pairwise_batch["chosen_attention_mask"])
                rejected_scores = training_model.score_prompt(pairwise_batch["rejected_input_ids"], pairwise_batch["rejected_attention_mask"])
                ranking_loss = -F.logsigmoid(self.ranking_beta * (chosen_scores - rejected_scores)).mean()
                loss = loss + self.ranking_weight * ranking_loss

        return (loss, outputs) if return_outputs else loss


def resolve_dtype(dtype_name: str) -> torch.dtype | str:
    mapping = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping[dtype_name]


def build_model(args: argparse.Namespace):
    LoraConfig, PeftModel, get_peft_model = load_optional_peft()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=resolve_dtype(args.dtype),
        trust_remote_code=True,
    )
    if args.resume_adapter_path:
        lm_model = PeftModel.from_pretrained(base_model, args.resume_adapter_path, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            target_modules="all-linear",
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        lm_model = get_peft_model(base_model, lora_config)
    model = VerifierTrainingModel(lm_model)
    if args.resume_head_path and Path(args.resume_head_path).exists():
        model.scalar_head.load_state_dict(torch.load(args.resume_head_path, map_location="cpu"))
    return tokenizer, model


def save_model_artifacts(model: VerifierTrainingModel, tokenizer, output_dir: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.lm_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    torch.save(model.scalar_head.state_dict(), Path(output_dir) / "verifier_scalar_head.pt")
    with open(Path(output_dir) / "verifier_scalar_head.meta.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "head_type": "linear_sigmoid_regression",
                "purpose": "training_regularizer_only",
                "online_used": False,
                "online_reward_source": "generated_scalar_score",
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train the verifier with LoRA SFT plus auxiliary scalar/ranking regularizers. "
            "The saved scalar_head is for training-time regularization only; online reward still uses generated JSON scalar_score."
        )
    )
    parser.add_argument("--model_path", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument("--train_file", default="data/processed/verifier_train.parquet")
    parser.add_argument("--val_file", default="data/processed/verifier_val.parquet")
    parser.add_argument("--pairwise_file", default=None)
    parser.add_argument("--output_dir", default="verifier/checkpoints/round0_verifier")
    parser.add_argument("--resume_adapter_path", default=None)
    parser.add_argument("--resume_head_path", default=None)
    parser.add_argument("--max_length", type=int, default=3072)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--logging_steps", type=int, default=20)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--pairwise_batch_size", type=int, default=2)
    parser.add_argument("--regression_weight", type=float, default=0.2)
    parser.add_argument("--ranking_weight", type=float, default=0.2)
    parser.add_argument("--ranking_beta", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    LOGGER.info("Training verifier with args: %s", vars(args))
    LOGGER.info(
        "Verifier online reward source is generated JSON scalar_score. "
        "scalar_head is trained only as an auxiliary regularizer and is not served through vLLM."
    )
    tokenizer, model = build_model(args)

    train_dataset = VerifierSFTDataset(args.train_file, tokenizer, max_length=args.max_length)
    val_dataset = VerifierSFTDataset(args.val_file, tokenizer, max_length=args.max_length)
    pairwise_dataset = PairwiseVerifierDataset(args.pairwise_file, tokenizer, max_length=args.max_length) if args.pairwise_file else None

    training_args = build_training_arguments(args)

    trainer = VerifierTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=SFTBatchCollator(tokenizer),
        pairwise_dataset=pairwise_dataset,
        pairwise_collator=PairwiseBatchCollator(tokenizer) if pairwise_dataset is not None else None,
        pairwise_batch_size=args.pairwise_batch_size,
        regression_weight=args.regression_weight,
        ranking_weight=args.ranking_weight,
        ranking_beta=args.ranking_beta,
    )
    trainer.train()
    if trainer.is_world_process_zero():
        save_model_artifacts(model, tokenizer, args.output_dir)
        LOGGER.info("Saved verifier artifacts to %s", args.output_dir)


if __name__ == "__main__":
    main()
