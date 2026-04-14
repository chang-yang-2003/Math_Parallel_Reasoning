#!/usr/bin/env python
"""交互式 planner LoRA 推理,用来肉眼检查输出 schema。

用法:
    python interactive_planner.py            # 默认 budget=mid
    python interactive_planner.py --budget high
    python interactive_planner.py --temperature 0.8 --top_p 0.95

输入:多行题目,空行结束提交;输入 :q 退出;:budget high|mid 切换。
"""
from __future__ import annotations

import argparse
import json
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from tools.convert_graph_json_to_trl_sft import build_system_prompt


def read_multiline(prompt: str = "> ") -> str:
    print("\n" + prompt + "(多行题目,空行结束;:q 退出;:budget mid|high 切换)")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            print()
            return ":q"
        if not line.strip() and lines:
            break
        if not line.strip() and not lines:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument(
        "--adapter",
        default="/root/autodl-tmp/PR_SFT_F/checkpoints/qwen3_4b_graph_planner_lora",
    )
    parser.add_argument("--budget", default="mid", choices=["mid", "high"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    print(f"Loading base {args.base_model} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(args.device)

    print(f"Applying LoRA {args.adapter} ...", flush=True)
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    budget = args.budget
    print(
        f"Ready. base={args.base_model} | adapter={args.adapter} | "
        f"budget={budget} | temperature={args.temperature} | top_p={args.top_p}"
    )

    while True:
        user_text = read_multiline()
        if user_text == ":q":
            print("bye")
            return
        if user_text.startswith(":budget"):
            parts = user_text.split()
            if len(parts) == 2 and parts[1] in ("mid", "high"):
                budget = parts[1]
                print(f"budget -> {budget}")
            else:
                print("usage: :budget mid|high")
            continue

        messages = [
            {"role": "system", "content": build_system_prompt(budget)},
            {
                "role": "user",
                "content": f"Domain: math\nBudget: {budget}\n\nProblem:\n{user_text}",
            },
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        do_sample = args.temperature > 0
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=do_sample,
                temperature=args.temperature if do_sample else 1.0,
                top_p=args.top_p if do_sample else 1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out[0][inputs.input_ids.shape[-1]:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        print("\n--- RAW ---")
        print(text)
        try:
            start = text.index("{")
            end = text.rindex("}") + 1
            parsed = json.loads(text[start:end])
            print("\n--- PARSED (keys: " + ", ".join(parsed.keys()) + ") ---")
            print(json.dumps(parsed, ensure_ascii=False, indent=2))
            branches = parsed.get("branches")
            if isinstance(branches, list) and branches:
                sample = branches[0]
                if isinstance(sample, dict):
                    print(
                        f"\n--- branches[0] keys: {list(sample.keys())} "
                        f"(expected by hard_checks: id/role/goal/input_text) ---"
                    )
            wno = parsed.get("why_not_others")
            print(
                f"--- why_not_others type: {type(wno).__name__} "
                f"(expected by hard_checks: list) ---"
            )
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"\n[JSON parse failed: {exc}]")


if __name__ == "__main__":
    main()
