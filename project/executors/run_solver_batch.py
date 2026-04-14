from __future__ import annotations

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from project.executors.solver_prompts import build_solver_messages, get_solver_strategy
from project.utils.io_utils import openai_chat_completion, read_jsonl, write_jsonl
from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.executors.run_solver_batch")
BOXED_PATTERN = re.compile(r"\\boxed\{([^}]*)\}")
THINK_OPEN_RE = re.compile(r"<think\b", re.IGNORECASE)
THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
# Primary delimiter: "### Final Answer" with variants.
# Accepted fallback synonyms (looser, grabbed only if primary missing):
#   "Conclusion:", "Answer:", "Final result:", "Final:"
FINAL_DELIM_RE = re.compile(
    r"(?mi)^\s*(?:#{2,}\s*|\*{1,2}\s*)?final\s+answer\b[\*:]*\s*"
)
FALLBACK_DELIM_RE = re.compile(
    r"(?mi)^\s*(?:#{2,}\s*|\*{1,2}\s*)?(?:conclusion|final\s+result|final|answer)\b[\*:]*\s*"
)
TAIL_FRACTION_FALLBACK = 0.4  # if no delimiter matched, keep last 40% of output


def extract_answer(text: str) -> str | None:
    match = BOXED_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else None


def has_final_delimiter(text: str) -> bool:
    return bool(FINAL_DELIM_RE.search(text))


def extract_summary_thinking(text: str) -> tuple[str, str]:
    """Return (summary, summary_source) for thinking-model outputs."""
    matches = list(THINK_CLOSE_RE.finditer(text))
    if matches:
        tail = text[matches[-1].end() :].strip()
        if tail:
            return tail, "think_stripped"
        return text.strip(), "think_empty_tail"
    if THINK_OPEN_RE.search(text):
        return text.strip(), "think_unclosed"
    return text.strip(), "no_tag"


def extract_summary_legacy(text: str) -> tuple[str, str]:
    """Return (summary, summary_source).

    summary_source values (best -> worst):
      "delim_matched"     primary `### Final Answer` delimiter hit
      "fallback_delim"    alternative delimiter (Conclusion/Answer/etc.) hit
      "tail_fraction"     no delimiter; kept last N% of output
      "full_output"       model produced too little to split; full text retained
    """
    matches = list(FINAL_DELIM_RE.finditer(text))
    if matches:
        tail = text[matches[-1].end() :].strip()
        if tail:
            return tail, "delim_matched"

    alt_matches = list(FALLBACK_DELIM_RE.finditer(text))
    if alt_matches:
        tail = text[alt_matches[-1].end() :].strip()
        if tail:
            return tail, "fallback_delim"

    clean = text.strip()
    if clean and len(clean) > 200:
        cut = int(len(clean) * (1 - TAIL_FRACTION_FALLBACK))
        nl = clean.find("\n", cut)
        if 0 < nl < len(clean):
            cut = nl + 1
        return clean[cut:].strip(), "tail_fraction"

    return clean, "full_output"


def extract_summary(text: str, strategy: str) -> tuple[str, str]:
    if strategy == "thinking":
        return extract_summary_thinking(text)
    return extract_summary_legacy(text)


def has_expected_summary(text: str, strategy: str) -> bool:
    if strategy == "thinking":
        _, source = extract_summary_thinking(text)
        return source == "think_stripped"
    return has_final_delimiter(text)


def solve_one(
    record: dict[str, Any],
    api_base: str,
    model_name: str,
    max_tokens: int,
    temperature: float,
    strategy: str,
    max_retries: int = 3,
) -> dict[str, Any]:
    text = ""
    attempts = 0
    for attempt in range(1, max_retries + 1):
        attempts = attempt
        response = openai_chat_completion(
            api_base=api_base,
            model=model_name,
            messages=build_solver_messages(record["branch_input_text"]),
            max_tokens=max_tokens,
            temperature=temperature if attempt == 1 else max(temperature, 0.3),
            top_p=1.0,
        )
        text = response["choices"][0]["message"]["content"]
        if has_expected_summary(text, strategy):
            break
        expected = "closed <think> block with a post-</think> summary" if strategy == "thinking" else "'### Final Answer' delimiter"
        LOGGER.warning(
            "Solver branch %s attempt %d missing %s, retrying",
            record.get("candidate_id"),
            attempt,
            expected,
        )
    summary, summary_source = extract_summary(text, strategy)
    return {
        "problem_id": record["problem_id"],
        "candidate_id": record["candidate_id"],
        "branch_id": record["branch_id"],
        "branch_role": record.get("branch_role"),
        "branch_output_text": text,
        "branch_summary": summary,
        "summary_source": summary_source,
        "solver_attempts": attempts,
        "extracted_answer": extract_answer(summary or text),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run solver batch inference through a local vLLM OpenAI-compatible API.")
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--api_base", default="http://127.0.0.1:8102/v1")
    parser.add_argument("--served_model_name", default="solver")
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    strategy = get_solver_strategy()
    rows = read_jsonl(args.input_file)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(
            executor.map(
                lambda row: solve_one(
                    row,
                    args.api_base,
                    args.served_model_name,
                    args.max_tokens,
                    args.temperature,
                    strategy,
                    args.max_retries,
                ),
                rows,
            )
        )
    write_jsonl(args.output_file, results)
    src_stats: dict[str, int] = {}
    att_stats: dict[int, int] = {}
    for result in results:
        src_stats[result["summary_source"]] = src_stats.get(result["summary_source"], 0) + 1
        att_stats[result["solver_attempts"]] = att_stats.get(result["solver_attempts"], 0) + 1
    LOGGER.info(
        "Wrote %d solver results to %s | strategy=%s | summary_source=%s | attempts=%s",
        len(results),
        args.output_file,
        strategy,
        src_stats,
        att_stats,
    )


if __name__ == "__main__":
    main()
