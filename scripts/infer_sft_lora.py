#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.convert_graph_json_to_trl_sft import build_system_prompt, build_user_prompt


DTYPE_MAP = {
    "auto": "auto",
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a Qwen3 base model plus LoRA adapter.")
    parser.add_argument("--adapter_path", required=True, help="Path to the trained LoRA adapter directory.")
    parser.add_argument("--base_model", default=None, help="Optional base model path. Defaults to adapter metadata.")
    parser.add_argument("--tokenizer_path", default=None, help="Optional tokenizer path. Defaults to adapter/base model.")
    parser.add_argument("--budget", choices=["mid", "high"], default="mid")
    parser.add_argument("--problem", default=None, help="Math problem text.")
    parser.add_argument("--problem_file", default=None, help="Path to a UTF-8 text file containing the problem.")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--dtype", choices=sorted(DTYPE_MAP.keys()), default="auto")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--output_file", default=None, help="Optional file path to save the raw model output.")
    parser.add_argument("--print_prompt", action="store_true", help="Print the rendered prompt to stderr before generation.")
    return parser.parse_args()


def load_problem(problem: str | None, problem_file: str | None) -> str:
    if bool(problem) == bool(problem_file):
        raise ValueError("Exactly one of --problem or --problem_file must be provided.")
    if problem is not None:
        text = problem.strip()
    else:
        text = Path(problem_file).read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("Problem text is empty.")
    return text


def resolve_base_model(adapter_path: str, base_model: str | None) -> str:
    if base_model:
        return base_model
    peft_config = PeftConfig.from_pretrained(adapter_path)
    resolved = peft_config.base_model_name_or_path
    if not resolved:
        raise ValueError("Could not infer base model from adapter metadata; please pass --base_model.")
    return resolved


def load_tokenizer(tokenizer_path: str | None, adapter_path: str, base_model: str):
    candidates = [path for path in [tokenizer_path, adapter_path, base_model] if path]
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            tokenizer = AutoTokenizer.from_pretrained(candidate, trust_remote_code=True)
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            return tokenizer
        except Exception as exc:  # pragma: no cover - simple fallback chain
            last_error = exc
    raise RuntimeError(f"Failed to load tokenizer from candidates {candidates}: {last_error}") from last_error


def build_generation_kwargs(args: argparse.Namespace, tokenizer) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "repetition_penalty": args.repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if args.temperature <= 0:
        kwargs["do_sample"] = False
    else:
        kwargs["do_sample"] = True
        kwargs["temperature"] = args.temperature
        kwargs["top_p"] = args.top_p
        if args.top_k > 0:
            kwargs["top_k"] = args.top_k
    return kwargs


def main() -> None:
    args = parse_args()

    problem = load_problem(args.problem, args.problem_file)
    base_model = resolve_base_model(args.adapter_path, args.base_model)
    tokenizer = load_tokenizer(args.tokenizer_path, args.adapter_path, base_model)

    torch_dtype = DTYPE_MAP[args.dtype]
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch_dtype,
        device_map=args.device_map,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    messages = [
        {"role": "system", "content": build_system_prompt(args.budget)},
        {"role": "user", "content": build_user_prompt(problem, args.budget)},
    ]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if args.print_prompt:
        print(prompt_text, file=sys.stderr)

    inputs = tokenizer(prompt_text, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(**inputs, **build_generation_kwargs(args, tokenizer))

    generated_ids = outputs[0][inputs["input_ids"].shape[-1] :]
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    if args.output_file:
        Path(args.output_file).write_text(response_text, encoding="utf-8")

    print(response_text)


if __name__ == "__main__":
    main()
