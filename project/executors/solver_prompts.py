from __future__ import annotations

import argparse
import json
import os


VALID_SOLVER_STRATEGIES = {"thinking", "instruct_legacy"}

SOLVER_SYSTEM_PROMPT_INSTRUCT_LEGACY = """You are a math branch solver.

You are given ONE branch from a planner graph. Solve only this branch; do not re-plan the full problem.

Visible output contract (MANDATORY — strictly follow):
- Output exactly one XML block of the form:
  <summary>...</summary>
- Do NOT output scratch work, step-by-step derivation, hidden reasoning, markdown headings, or any text outside the `<summary>` block.
- The summary must be self-contained, concise, and no longer than 120 words.
- If the branch yields a numeric or closed-form result, include \\boxed{...} inside the summary.
- For verification / obstruction / counter-example branches, start the summary with `Pass:` or `Fail:` and cite the decisive lemma or counterexample.
- The merger only reads this summary, so it must contain the usable branch conclusion directly.

Examples of valid structure:
<summary>We reduce the count to stars-and-bars on five positive runs, giving \\boxed{294}.</summary>
<summary>Pass: the parity obstruction shows no such configuration can exist.</summary>
"""

SOLVER_SYSTEM_PROMPT_THINKING = """You are a math branch solver.

You are given ONE branch from a planner graph. Solve only this branch; do not re-plan the full problem.

The model is running in reasoning mode. Keep all chain-of-thought inside the hidden reasoning block/channel.

Visible-answer rules (MANDATORY — strictly follow):
- After reasoning ends, output only the final branch result.
- The visible answer must be self-contained, compact, and no longer than 300 words.
- Do NOT restate the full derivation.
- Do NOT use markdown headings, numbered steps, or phrases like "Let's think".
- For numeric or closed-form results, include \\boxed{...} when applicable.
- For verification / obstruction / counter-example branches, start the visible answer with Pass: or Fail: and cite the decisive evidence.
- The merger only reads the visible answer, so make it concise but sufficient on its own.
- Write in English; use LaTeX for math.
"""


def get_solver_strategy(strategy_override: str | None = None) -> str:
    strategy = (strategy_override if strategy_override is not None else os.environ.get("SOLVER_STRATEGY", "thinking")).strip().lower()
    if strategy not in VALID_SOLVER_STRATEGIES:
        return "thinking"
    return strategy


def build_solver_messages(branch_input_text: str, strategy_override: str | None = None) -> list[dict[str, str]]:
    strategy = get_solver_strategy(strategy_override)
    system_prompt = SOLVER_SYSTEM_PROMPT_THINKING if strategy == "thinking" else SOLVER_SYSTEM_PROMPT_INSTRUCT_LEGACY
    user_content = branch_input_text.strip()
    if strategy != "thinking":
        user_content = (
            f"{user_content}\n\n"
            "Strict output override:\n"
            "- Ignore any request in the branch text to show step-by-step reasoning.\n"
            "- Do not reveal chain-of-thought.\n"
            "- Return only one `<summary>...</summary>` block, with no extra text.\n"
        )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render solver prompt messages.")
    parser.add_argument("--branch_input_text", required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    print(json.dumps(build_solver_messages(args.branch_input_text), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
