from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable

from project.utils.json_utils import safe_json_loads


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8").lstrip("\ufeff")


def load_json_records_from_text(text: str) -> list[Any]:
    stripped = text.strip()
    if not stripped:
        return []
    try:
        payload = json.loads(stripped)
        if isinstance(payload, list):
            return payload
        return [payload]
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    rows: list[Any] = []
    index = 0
    while index < len(text):
        while index < len(text) and text[index].isspace():
            index += 1
        if index >= len(text):
            break
        try:
            obj, next_index = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            line = text[index:].splitlines()[0].strip()
            fallback = safe_json_loads(line, default=None)
            if fallback is not None:
                rows.append(fallback)
                index += len(line)
                continue
            break
        rows.append(obj)
        index = next_index
    return rows


def load_json_records(path: str | Path) -> list[Any]:
    return load_json_records_from_text(read_text(path))


def collect_files(roots: list[str | Path], suffixes: tuple[str, ...] = (".json", ".jsonl", ".txt")) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        path = Path(root)
        if not path.exists():
            continue
        if path.is_file() and path.suffix.lower() in suffixes:
            files.append(path)
            continue
        for child in path.rglob("*"):
            if child.is_file() and child.suffix.lower() in suffixes:
                files.append(child)
    return sorted(files)


def stable_problem_id(problem_text: str, prefix: str = "problem") -> str:
    digest = hashlib.md5(problem_text.strip().encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def deep_get(mapping: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    current: Any = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def copy_or_replace(src: str | Path, dst: str | Path) -> None:
    src_path = Path(src)
    dst_path = Path(dst)
    # Skip when src and dst already resolve to the same on-disk path. Otherwise
    # the dst-removal step below would also delete the source (since they alias),
    # and the subsequent copy would raise FileNotFoundError. Used by callers like
    # save_round_artifacts.py that pass `outputs/round_<i>/metrics/foo.json` as
    # both the source (already in place) and the destination.
    try:
        if src_path.exists() and dst_path.exists() and src_path.resolve() == dst_path.resolve():
            return
    except OSError:
        pass
    if dst_path.exists():
        if dst_path.is_dir() and not dst_path.is_symlink():
            shutil.rmtree(dst_path)
        else:
            dst_path.unlink()
    ensure_dir(dst_path.parent)
    if src_path.is_dir():
        shutil.copytree(src_path, dst_path)
    else:
        shutil.copy2(src_path, dst_path)


def wait_for_http_ready(url: str, timeout_s: float = 180.0, interval_s: float = 2.0) -> None:
    deadline = time.time() + timeout_s
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                if 200 <= response.status < 500:
                    return
        except Exception as exc:  # pragma: no cover - network/system dependent
            last_error = exc
        time.sleep(interval_s)
    raise TimeoutError(f"Service did not become ready: {url}; last_error={last_error}")


def openai_chat_completion(
    *,
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 1024,
    top_p: float = 1.0,
    n: int = 1,
    extra_body: dict[str, Any] | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "n": n,
    }
    if extra_body:
        payload.update(extra_body)
    request = urllib.request.Request(
        url=f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # pragma: no cover - network/system dependent
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {exc.code} from {request.full_url}: {body}") from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect JSONL or JSON records from a path.")
    parser.add_argument("--path", required=True)
    parser.add_argument("--head", type=int, default=3)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    rows = load_json_records(args.path) if Path(args.path).suffix.lower() != ".jsonl" else read_jsonl(args.path)
    print(json.dumps(rows[: args.head], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

