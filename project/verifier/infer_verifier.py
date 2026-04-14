from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from project.utils.io_utils import openai_chat_completion, read_jsonl, write_jsonl
from project.utils.json_utils import safe_json_loads
from project.utils.logging_utils import get_logger, setup_logging
from project.verifier.build_verifier_sft_dataset import VERIFIER_SYSTEM_PROMPT, build_user_content


LOGGER = get_logger("project.verifier.infer_verifier")


def load_optional_peft():
    try:
        from peft import PeftModel
    except ImportError as exc:  # pragma: no cover - depends on server env
        raise RuntimeError("Local verifier LoRA inference requires peft.") from exc
    return PeftModel


def build_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    normalized_record = dict(record)
    if "candidate_plan" not in normalized_record and "planner_graph" in normalized_record:
        normalized_record["candidate_plan"] = normalized_record["planner_graph"]
    return [
        {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(normalized_record, include_hidden_rubric=False)},
    ]


def parse_single_record(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.input_file:
        return read_jsonl(args.input_file)
    if not args.problem:
        raise ValueError("Provide --input_file or --problem.")
    if bool(args.candidate_plan) == bool(args.candidate_plan_file):
        raise ValueError("Provide exactly one of --candidate_plan or --candidate_plan_file.")
    candidate_plan_text = args.candidate_plan if args.candidate_plan else Path(args.candidate_plan_file).read_text(encoding="utf-8")
    candidate_plan = safe_json_loads(candidate_plan_text, default=None)
    if not isinstance(candidate_plan, dict):
        raise ValueError("candidate_plan must be a valid JSON object.")
    return [
        {
            "problem_id": args.problem_id or "single_problem",
            "candidate_id": args.candidate_id or "single_candidate",
            "original_problem": args.problem,
            "candidate_plan": candidate_plan,
        }
    ]


def run_server(records: list[dict[str, Any]], api_base: str, model_name: str, max_tokens: int, temperature: float) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for record in records:
        response = openai_chat_completion(
            api_base=api_base,
            model=model_name,
            messages=build_messages(record),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=1.0,
        )
        text = response["choices"][0]["message"]["content"]
        payload = safe_json_loads(text, default={})
        outputs.append(
            {
                "problem_id": record.get("problem_id"),
                "candidate_id": record.get("candidate_id"),
                "verifier_raw_text": text,
                "verifier_output": payload,
            }
        )
    return outputs


def run_local(
    records: list[dict[str, Any]],
    model_path: str,
    adapter_path: str | None,
    max_tokens: int,
    temperature: float,
    dtype: str,
) -> list[dict[str, Any]]:
    tokenizer_source = adapter_path or model_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype_map = {"auto": "auto", "bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype_map[dtype],
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path:
        PeftModel = load_optional_peft()
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    outputs: list[dict[str, Any]] = []
    for record in records:
        messages = build_messages(record)
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        generation_kwargs = {"max_new_tokens": max_tokens, "pad_token_id": tokenizer.pad_token_id}
        if temperature <= 0:
            generation_kwargs["do_sample"] = False
        else:
            generation_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 1.0})
        with torch.inference_mode():
            outputs_ids = model.generate(**inputs, **generation_kwargs)
        generated = outputs_ids[0][inputs["input_ids"].shape[-1] :]
        raw_text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        outputs.append(
            {
                "problem_id": record.get("problem_id"),
                "candidate_id": record.get("candidate_id"),
                "verifier_raw_text": raw_text,
                "verifier_output": safe_json_loads(raw_text, default={}),
            }
        )
    return outputs


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run verifier inference locally or through a vLLM server. "
            "Online callers consume the verifier's generated JSON scalar_score; the training scalar_head is not used here."
        )
    )
    parser.add_argument("--mode", choices=["local", "server"], default="local")
    parser.add_argument("--model_path", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--api_base", default="http://127.0.0.1:8101/v1")
    parser.add_argument("--served_model_name", default="verifier")
    parser.add_argument("--input_file", default=None)
    parser.add_argument("--output_file", default=None)
    parser.add_argument("--problem", default=None)
    parser.add_argument("--problem_id", default=None)
    parser.add_argument("--candidate_id", default=None)
    parser.add_argument("--candidate_plan", default=None)
    parser.add_argument("--candidate_plan_file", default=None)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    records = parse_single_record(args)
    if args.mode == "server":
        outputs = run_server(records, api_base=args.api_base, model_name=args.served_model_name, max_tokens=args.max_tokens, temperature=args.temperature)
    else:
        outputs = run_local(records, model_path=args.model_path, adapter_path=args.adapter_path, max_tokens=args.max_tokens, temperature=args.temperature, dtype=args.dtype)
    if args.output_file:
        write_jsonl(args.output_file, outputs)
    else:
        print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
