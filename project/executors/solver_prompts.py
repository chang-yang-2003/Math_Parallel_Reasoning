from __future__ import annotations

import argparse
import json
import os


VALID_SOLVER_STRATEGIES = {"thinking", "instruct_legacy"}

SOLVER_SYSTEM_PROMPT_INSTRUCT_LEGACY = """You are a math branch solver.

You are given ONE branch from a planner graph. Solve only this branch; do not re-plan the full problem.

Output format (MANDATORY — strictly follow):
- First, reason in compact prose. Do NOT use `### Step 1`, `### Step 2`, or any numbered markdown sub-headings inside the reasoning. Use short paragraphs or inline sentences so you reach the conclusion quickly.
- Once you have the conclusion, emit the exact delimiter `### Final Answer` on its own line.
- After the `### Final Answer` delimiter, output the self-contained result for this branch:
  * Include \\boxed{...} if the branch yields a numeric or closed-form answer.
  * For verification / obstruction / counter-example branches, state Pass or Fail and cite the decisive counterexample or lemma.
  * The merger only reads this post-delimiter section, so make it self-contained.
- Write in English; use LaTeX for math.

You MUST include the exact line `### Final Answer` — omitting it is considered a failure.

Example skeleton (structure only, do not copy content):

(compact reasoning in short paragraphs)

### Final Answer
(concise branch result, with \\boxed{...} if applicable)
"""

SOLVER_SYSTEM_PROMPT_THINKING = """You are a math branch solver.

You are given ONE branch from a planner graph. Solve only this branch; do not re-plan the full problem.

Output format (MANDATORY — strictly follow):
- Put ALL reasoning inside a single <think>...</think> block.
- After </think>, output only the concise final result for this branch.
- For numeric or closed-form results, include \\boxed{...} when applicable.
- For verification / obstruction / counter-example branches, state Pass or Fail and cite the decisive evidence.
- The merger ignores the <think> block and only reads the post-</think> summary, so keep that summary self-contained.
- Write in English; use LaTeX for math.
"""


def get_solver_strategy() -> str:
    strategy = os.environ.get("SOLVER_STRATEGY", "thinking").strip().lower()
    if strategy not in VALID_SOLVER_STRATEGIES:
        return "thinking"
    return strategy


def build_solver_messages(branch_input_text: str) -> list[dict[str, str]]:
    strategy = get_solver_strategy()
    system_prompt = SOLVER_SYSTEM_PROMPT_THINKING if strategy == "thinking" else SOLVER_SYSTEM_PROMPT_INSTRUCT_LEGACY
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": branch_input_text.strip()},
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
