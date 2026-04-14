from __future__ import annotations

import argparse
import json
import re
from typing import Any


FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def strip_code_fences(text: str) -> str:
    match = FENCE_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def extract_first_json_span(text: str) -> str | None:
    cleaned = strip_code_fences(text)
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char not in "[{":
            continue
        try:
            _, end = decoder.raw_decode(cleaned[index:])
            return cleaned[index : index + end]
        except json.JSONDecodeError:
            continue
    return None


def safe_json_loads(text: str, default: Any = None) -> Any:
    if text is None:
        return default
    candidate = extract_first_json_span(text)
    if candidate is None:
        return default
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return default


def to_pretty_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract and pretty-print the first JSON object found in text.")
    parser.add_argument("--text", default=None)
    parser.add_argument("--file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if bool(args.text) == bool(args.file):
        raise SystemExit("Provide exactly one of --text or --file.")
    text = args.text if args.text is not None else open(args.file, "r", encoding="utf-8").read()
    payload = safe_json_loads(text, default=None)
    if payload is None:
        raise SystemExit("No valid JSON found.")
    print(to_pretty_json(payload))


if __name__ == "__main__":
    main()

