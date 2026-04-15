from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import pandas as pd

from project.executors.merger_prompts import build_merger_messages
from project.executors.run_merger_batch import UNSAFE_SUMMARY_SOURCES, has_unsafe_solver_summaries
from project.executors.run_solver_batch import (
    build_output_text,
    extract_answer,
    extract_summary,
    has_expected_summary,
)
from project.executors.solver_prompts import build_solver_messages
from project.planner.planner_prompts import build_planner_messages
from project.reward.hard_checks import run_hard_checks
from project.utils.io_utils import ensure_dir, openai_chat_completion, read_jsonl, wait_for_http_ready, write_jsonl
from project.utils.json_utils import safe_json_loads
from project.utils.logging_utils import get_logger, setup_logging
from project.utils.math_answer_utils import compare_answers


LOGGER = get_logger("project.pipeline.eval_aime_passk")


@dataclass
class ManagedService:
    name: str
    cmd: list[str]
    env: dict[str, str]
    health_url: str
    log_file: str
    process: subprocess.Popen | None = None
    log_handle: Any = None

    def __enter__(self) -> "ManagedService":
        Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
        self.log_handle = open(self.log_file, "w", encoding="utf-8")
        self.process = subprocess.Popen(
            self.cmd,
            cwd=Path(__file__).resolve().parents[2],
            env=self.env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
        )
        wait_for_http_ready(self.health_url, timeout_s=300.0, interval_s=3.0)
        LOGGER.info("Service %s ready at %s", self.name, self.health_url)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
        if self.log_handle is not None:
            self.log_handle.close()


def build_env(cuda_visible_devices: str | None = None) -> dict[str, str]:
    repo_root = Path(__file__).resolve().parents[2]
    python_bin_dir = str(Path(sys.executable).resolve().parent)
    env = os.environ.copy()
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    env["PATH"] = f"{python_bin_dir}{os.pathsep}{env['PATH']}" if env.get("PATH") else python_bin_dir
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(repo_root)
    return env


@contextmanager
def start_service(
    *,
    name: str,
    script_path: str,
    log_file: str,
    port: int,
    extra_env: dict[str, str],
) -> Iterator[ManagedService]:
    env = build_env(extra_env.get("CUDA_VISIBLE_DEVICES"))
    env.update(extra_env)
    with ManagedService(
        name=name,
        cmd=["bash", script_path],
        env=env,
        health_url=f"http://127.0.0.1:{port}/health",
        log_file=log_file,
    ) as service:
        yield service


def normalize_prompt_messages(prompt_value: Any) -> list[dict[str, str]]:
    if hasattr(prompt_value, "tolist"):
        prompt_value = prompt_value.tolist()
    if isinstance(prompt_value, tuple):
        prompt_value = list(prompt_value)
    if not isinstance(prompt_value, list):
        raise ValueError(f"Unsupported prompt payload type: {type(prompt_value)!r}")

    messages: list[dict[str, str]] = []
    for item in prompt_value:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user").strip() or "user"
        content = str(item.get("content") or "").strip()
        if content:
            messages.append({"role": role, "content": content})
    if not messages:
        raise ValueError("Prompt payload produced no valid chat messages.")
    return messages


def extract_original_problem(messages: list[dict[str, str]]) -> str:
    user_contents = [message["content"].strip() for message in messages if message.get("role") == "user" and message.get("content")]
    if user_contents:
        return "\n\n".join(user_contents)
    return "\n\n".join(message["content"].strip() for message in messages if message.get("content"))


def load_aime_rows(parquet_path: str) -> list[dict[str, Any]]:
    frame = pd.read_parquet(parquet_path)
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        messages = normalize_prompt_messages(record["prompt"])
        reward_model = record.get("reward_model") or {}
        rows.append(
            {
                "problem_id": str(record["id"]),
                "dataset": str(record.get("data_source") or Path(parquet_path).stem),
                "messages": messages,
                "original_problem": extract_original_problem(messages),
                "answer_key": reward_model.get("ground_truth"),
            }
        )
    return rows


def parallel_collect(
    items: Iterable[Any],
    worker: Callable[[Any], Any],
    *,
    max_workers: int,
    label: str,
    log_every: int = 50,
) -> list[Any]:
    item_list = list(items)
    if not item_list:
        return []
    results: list[Any] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(worker, item) for item in item_list]
        total = len(futures)
        for index, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if index == 1 or index % log_every == 0 or index == total:
                LOGGER.info("%s progress: %d/%d", label, index, total)
    return results


def pass_at_k_estimate(num_samples: int, num_correct: int, k: int) -> float:
    if num_samples <= 0 or k <= 0:
        return 0.0
    k = min(k, num_samples)
    if num_correct <= 0:
        return 0.0
    if num_samples - num_correct < k:
        return 1.0
    failure = 1.0
    for i in range(k):
        failure *= (num_samples - num_correct - i) / (num_samples - i)
    return 1.0 - failure


def compare_text_samples(
    *,
    model_label: str,
    dataset: str,
    problem_id: str,
    answer_key: Any,
    samples: list[dict[str, Any]],
    num_samples: int,
    k_values: list[int],
) -> dict[str, Any]:
    ordered = sorted(samples, key=lambda item: int(item["sample_index"]))
    if len(ordered) < num_samples:
        missing_from = len(ordered) + 1
        for sample_index in range(missing_from, num_samples + 1):
            ordered.append(
                {
                    "model_label": model_label,
                    "dataset": dataset,
                    "problem_id": problem_id,
                    "sample_index": sample_index,
                    "status": "missing_sample",
                    "raw_text": "",
                    "extracted_answer": None,
                    "final_correct": 0.0,
                    "comparison_method": "missing_sample",
                }
            )

    num_correct = sum(1 for sample in ordered if float(sample.get("final_correct") or 0.0) >= 1.0)
    problem_summary = {
        "model_label": model_label,
        "dataset": dataset,
        "problem_id": problem_id,
        "answer_key": answer_key,
        "num_samples": num_samples,
        "num_correct_samples": num_correct,
        "sample_accuracy": num_correct / float(num_samples),
        "pass_at_k": {str(k): pass_at_k_estimate(num_samples, num_correct, k) for k in k_values},
        "samples": ordered,
    }
    return problem_summary


def summarize_problem_results(problem_results: list[dict[str, Any]], k_values: list[int]) -> dict[str, Any]:
    if not problem_results:
        return {"num_problems": 0, "pass_at_k": {str(k): 0.0 for k in k_values}}
    summary = {
        "num_problems": len(problem_results),
        "mean_sample_accuracy": sum(float(item["sample_accuracy"]) for item in problem_results) / len(problem_results),
        "mean_correct_samples": sum(int(item["num_correct_samples"]) for item in problem_results) / len(problem_results),
        "pass_at_k": {
            str(k): sum(float(item["pass_at_k"][str(k)]) for item in problem_results) / len(problem_results) for k in k_values
        },
    }
    return summary


def write_markdown_summary(path: str, summary: dict[str, Any], k_values: list[int]) -> None:
    lines = [
        "# AIME pass@k Evaluation",
        "",
        f"- generated_at_utc: {summary['generated_at_utc']}",
        f"- num_samples_per_problem: {summary['num_samples_per_problem']}",
        "",
        "| model | dataset | mean_sample_accuracy | mean_correct_samples | "
        + " | ".join([f"pass@{k}" for k in k_values])
        + " |",
        "|---|---:|---:|---:|"
        + "|".join(["---:" for _ in k_values])
        + "|",
    ]
    for model_entry in summary["models"]:
        for dataset_name, dataset_summary in model_entry["datasets"].items():
            row = [
                model_entry["model_label"],
                dataset_name,
                f"{dataset_summary['mean_sample_accuracy']:.4f}",
                f"{dataset_summary['mean_correct_samples']:.4f}",
            ] + [f"{dataset_summary['pass_at_k'][str(k)]:.4f}" for k in k_values]
            lines.append("| " + " | ".join(row) + " |")
        overall = model_entry["overall"]
        row = [
            model_entry["model_label"],
            "OVERALL",
            f"{overall['mean_sample_accuracy']:.4f}",
            f"{overall['mean_correct_samples']:.4f}",
        ] + [f"{overall['pass_at_k'][str(k)]:.4f}" for k in k_values]
        lines.append("| " + " | ".join(row) + " |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_output_root(args: argparse.Namespace) -> Path:
    if args.output_dir:
        return Path(args.output_dir)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return Path("outputs") / f"aime_passk_round1_{stamp}"


def direct_request_one(problem: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    try:
        response = openai_chat_completion(
            api_base=args.direct_api_base,
            model=args.direct_served_model_name,
            messages=problem["messages"],
            temperature=args.direct_temperature,
            max_tokens=args.direct_max_tokens,
            top_p=args.direct_top_p,
            n=args.num_samples,
            timeout=args.direct_timeout,
        )
        choices = response.get("choices", [])
        for sample_index, choice in enumerate(choices, start=1):
            raw_text = str(choice.get("message", {}).get("content") or "")
            compare = compare_answers(raw_text, problem["answer_key"])
            samples.append(
                {
                    "model_label": "base_direct",
                    "dataset": problem["dataset"],
                    "problem_id": problem["problem_id"],
                    "sample_index": sample_index,
                    "status": "ok",
                    "finish_reason": choice.get("finish_reason"),
                    "raw_text": raw_text,
                    "extracted_answer": compare["extracted_answer"],
                    "final_correct": compare["final_correct"],
                    "comparison_method": compare["comparison_method"],
                }
            )
    except Exception as exc:
        LOGGER.exception("Direct generation failed for %s", problem["problem_id"])
        samples.append(
            {
                "model_label": "base_direct",
                "dataset": problem["dataset"],
                "problem_id": problem["problem_id"],
                "sample_index": 1,
                "status": f"request_error: {exc}",
                "raw_text": "",
                "extracted_answer": None,
                "final_correct": 0.0,
                "comparison_method": "request_error",
            }
        )
    return compare_text_samples(
        model_label="base_direct",
        dataset=problem["dataset"],
        problem_id=problem["problem_id"],
        answer_key=problem["answer_key"],
        samples=samples,
        num_samples=args.num_samples,
        k_values=args.k_values,
    )


def planner_request_one(problem: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    try:
        response = openai_chat_completion(
            api_base=args.planner_api_base,
            model=args.planner_served_model_name,
            messages=build_planner_messages(problem["original_problem"], budget=args.planner_budget),
            temperature=args.planner_temperature,
            max_tokens=args.planner_max_tokens,
            top_p=args.planner_top_p,
            n=args.num_samples,
            timeout=args.planner_timeout,
        )
        choices = response.get("choices", [])
        for sample_index, choice in enumerate(choices, start=1):
            text = str(choice.get("message", {}).get("content") or "")
            parsed = safe_json_loads(text, default=None)
            outputs.append(
                {
                    "dataset": problem["dataset"],
                    "problem_id": problem["problem_id"],
                    "candidate_id": f"{problem['problem_id']}__sample_{sample_index}",
                    "sample_index": sample_index,
                    "original_problem": problem["original_problem"],
                    "planner_raw_text": text,
                    "planner_graph": parsed if isinstance(parsed, dict) else None,
                    "answer_key": problem["answer_key"],
                }
            )
        if not outputs:
            outputs.append(
                {
                    "dataset": problem["dataset"],
                    "problem_id": problem["problem_id"],
                    "candidate_id": f"{problem['problem_id']}__sample_1",
                    "sample_index": 1,
                    "original_problem": problem["original_problem"],
                    "planner_raw_text": "",
                    "planner_graph": None,
                    "answer_key": problem["answer_key"],
                    "planner_error": "empty_choices",
                }
            )
    except Exception as exc:
        LOGGER.exception("Planner rollout failed for %s", problem["problem_id"])
        outputs.append(
            {
                "dataset": problem["dataset"],
                "problem_id": problem["problem_id"],
                "candidate_id": f"{problem['problem_id']}__sample_1",
                "sample_index": 1,
                "original_problem": problem["original_problem"],
                "planner_raw_text": "",
                "planner_graph": None,
                "answer_key": problem["answer_key"],
                "planner_error": str(exc),
            }
        )
    return outputs


def solve_branch_one(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    strategy = args.solver_strategy
    text = ""
    message: dict[str, Any] = {}
    attempts = 0
    for attempt in range(1, args.solver_max_retries + 1):
        attempts = attempt
        request_max_tokens = (
            args.solver_max_tokens
            if strategy != "thinking" or attempt == 1
            else max(args.solver_max_tokens, args.solver_retry_max_tokens)
        )
        response = openai_chat_completion(
            api_base=args.solver_api_base,
            model=args.solver_served_model_name,
            messages=build_solver_messages(row["branch_input_text"], strategy),
            max_tokens=request_max_tokens,
            temperature=args.solver_temperature if attempt == 1 else max(args.solver_temperature, 0.3),
            top_p=1.0,
            timeout=args.solver_timeout,
        )
        message = response["choices"][0]["message"]
        text = build_output_text(message, strategy)
        if has_expected_summary(message, strategy):
            break
        LOGGER.warning(
            "Solver branch missing %s; candidate=%s branch=%s attempt=%d",
            "visible answer tail" if strategy == "thinking" else "final-answer delimiter",
            row.get("candidate_id"),
            row.get("branch_id"),
            attempt,
        )
    summary, summary_source = extract_summary(message, strategy)
    return {
        "problem_id": row["problem_id"],
        "candidate_id": row["candidate_id"],
        "branch_id": row["branch_id"],
        "branch_role": row.get("branch_role"),
        "branch_output_text": text,
        "branch_summary": summary,
        "summary_source": summary_source,
        "solver_attempts": attempts,
        "extracted_answer": extract_answer(summary or text),
    }


def merge_candidate_one(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    response = openai_chat_completion(
        api_base=args.merger_api_base,
        model=args.merger_served_model_name,
        messages=build_merger_messages(row["original_problem"], row["planner_graph"], row["branch_outputs"]),
        max_tokens=args.merger_max_tokens,
        temperature=0.0,
        top_p=1.0,
        timeout=args.merger_timeout,
    )
    choice = response["choices"][0]
    text = str(choice["message"]["content"] or "")
    compare = compare_answers(text, row.get("answer_key"))
    return {
        "candidate_id": row["candidate_id"],
        "final_answer_text": text,
        "finish_reason": choice.get("finish_reason"),
        "extracted_answer": compare["extracted_answer"],
        "final_correct": compare["final_correct"],
        "comparison_method": compare["comparison_method"],
        "status": "ok",
    }


def evaluate_direct(problems: list[dict[str, Any]], args: argparse.Namespace, output_root: Path) -> dict[str, Any]:
    model_dir = ensure_dir(output_root / "base_direct")
    results = parallel_collect(
        problems,
        lambda problem: direct_request_one(problem, args),
        max_workers=args.direct_workers,
        label="base_direct",
        log_every=10,
    )
    sample_rows = [sample for result in sorted(results, key=lambda item: (item["dataset"], item["problem_id"])) for sample in result["samples"]]
    write_jsonl(model_dir / "problem_results.jsonl", results)
    write_jsonl(model_dir / "sample_results.jsonl", sample_rows)
    return {
        "model_label": "base_direct",
        "problem_results": results,
    }


def evaluate_pipeline(
    problems: list[dict[str, Any]],
    args: argparse.Namespace,
    output_root: Path,
    logs_dir: Path,
) -> dict[str, Any]:
    model_dir = ensure_dir(output_root / "round1_pipeline")

    with start_service(
        name="planner",
        script_path="project/planner/serve_planner_vllm.sh",
        log_file=str(logs_dir / "planner_service.log"),
        port=args.planner_port,
        extra_env={
            "CUDA_VISIBLE_DEVICES": args.cuda_devices,
            "BASE_MODEL_PATH": args.base_model_path,
            "LORA_PATH": args.planner_lora_path,
            "PORT": str(args.planner_port),
            "TENSOR_PARALLEL_SIZE": str(args.tensor_parallel_size),
            "MAX_MODEL_LEN": str(args.service_max_model_len),
            "GPU_MEMORY_UTILIZATION": str(args.service_gpu_memory_utilization),
            "MAX_NUM_SEQS": str(args.service_max_num_seqs),
            "MAX_NUM_BATCHED_TOKENS": str(args.service_max_num_batched_tokens),
            "DTYPE": args.dtype,
            "SERVED_MODEL_NAME": args.planner_served_model_name,
        },
    ):
        planner_candidates_nested = parallel_collect(
            problems,
            lambda problem: planner_request_one(problem, args),
            max_workers=args.planner_workers,
            label="planner_rollout",
            log_every=10,
        )
    planner_candidates = [item for chunk in planner_candidates_nested for item in chunk]
    write_jsonl(model_dir / "planner_candidates.jsonl", planner_candidates)

    candidate_records: dict[str, dict[str, Any]] = {}
    hard_check_rows: list[dict[str, Any]] = []
    solver_rows: list[dict[str, Any]] = []

    for candidate in planner_candidates:
        candidate_id = candidate["candidate_id"]
        sample_index = int(candidate["sample_index"])
        record = {
            "model_label": "round1_pipeline",
            "dataset": candidate["dataset"],
            "problem_id": candidate["problem_id"],
            "candidate_id": candidate_id,
            "sample_index": sample_index,
            "status": "planner_ok",
            "planner_raw_text": candidate.get("planner_raw_text") or "",
            "planner_graph": candidate.get("planner_graph"),
            "answer_key": candidate.get("answer_key"),
            "original_problem": candidate.get("original_problem"),
            "final_answer_text": "",
            "extracted_answer": None,
            "final_correct": 0.0,
            "comparison_method": "planner_pending",
        }
        candidate_records[candidate_id] = record

        parsed_solution = candidate.get("planner_graph") or candidate.get("planner_raw_text")
        check = run_hard_checks(parsed_solution)
        hard_check_rows.append(
            {
                "dataset": candidate["dataset"],
                "problem_id": candidate["problem_id"],
                "candidate_id": candidate_id,
                "sample_index": sample_index,
                **check,
            }
        )
        if check["fatal"]:
            record["status"] = "planner_fatal"
            record["comparison_method"] = "planner_fatal"
            record["planner_reasons"] = check["reasons"]
            continue

        planner_graph = check["payload"]
        record["planner_graph"] = planner_graph
        record["branch_count"] = len(planner_graph.get("branches", []))
        for branch in planner_graph.get("branches", []):
            solver_rows.append(
                {
                    "problem_id": candidate["problem_id"],
                    "candidate_id": candidate_id,
                    "branch_id": branch["id"],
                    "branch_role": branch.get("role"),
                    "branch_input_text": branch["input_text"],
                }
            )

    write_jsonl(model_dir / "planner_hard_checks.jsonl", hard_check_rows)
    write_jsonl(model_dir / "solver_inputs.jsonl", solver_rows)

    with start_service(
        name="solver",
        script_path="project/executors/serve_solver_vllm.sh",
        log_file=str(logs_dir / "solver_service.log"),
        port=args.solver_port,
        extra_env={
            "CUDA_VISIBLE_DEVICES": args.cuda_devices,
            "SOLVER_MODEL_PATH": args.solver_model_path,
            "REASONING_PARSER": "deepseek_r1" if args.solver_strategy == "thinking" else "",
            "PORT": str(args.solver_port),
            "TENSOR_PARALLEL_SIZE": str(args.tensor_parallel_size),
            "MAX_MODEL_LEN": str(args.service_max_model_len),
            "GPU_MEMORY_UTILIZATION": str(args.service_gpu_memory_utilization),
            "MAX_NUM_SEQS": str(args.service_max_num_seqs),
            "MAX_NUM_BATCHED_TOKENS": str(args.service_max_num_batched_tokens),
            "DTYPE": args.dtype,
            "SERVED_MODEL_NAME": args.solver_served_model_name,
        },
    ):
        solver_results = parallel_collect(
            solver_rows,
            lambda row: _safe_solve_branch(row, args),
            max_workers=args.solver_workers,
            label="solver_branches",
            log_every=100,
        )
    write_jsonl(model_dir / "solver_results.jsonl", solver_results)

    branches_by_candidate: dict[str, list[dict[str, Any]]] = {}
    for row in solver_results:
        branches_by_candidate.setdefault(row["candidate_id"], []).append(row)

    merger_rows: list[dict[str, Any]] = []
    for candidate_id, record in sorted(candidate_records.items(), key=lambda item: item[0]):
        if record["status"] == "planner_fatal":
            continue

        planner_graph = record.get("planner_graph") or {}
        expected_branch_count = len(planner_graph.get("branches", []))
        branch_outputs = sorted(branches_by_candidate.get(candidate_id, []), key=lambda item: int(item["branch_id"]))
        record["branch_outputs"] = branch_outputs
        record["solver_attempts_max"] = max((int(item.get("solver_attempts", 0)) for item in branch_outputs), default=0)

        if any(item.get("status") == "solver_error" for item in branch_outputs) or len(branch_outputs) != expected_branch_count:
            record["status"] = "solver_error"
            record["comparison_method"] = "solver_error"
            continue

        if has_unsafe_solver_summaries(branch_outputs):
            record["status"] = "unsafe_summary"
            record["comparison_method"] = "unsafe_summary"
            record["unsafe_summary_sources"] = [item.get("summary_source") for item in branch_outputs if item.get("summary_source") in UNSAFE_SUMMARY_SOURCES]
            continue

        merger_rows.append(
            {
                "candidate_id": candidate_id,
                "original_problem": record["original_problem"],
                "planner_graph": planner_graph,
                "branch_outputs": branch_outputs,
                "answer_key": record["answer_key"],
            }
        )

    write_jsonl(model_dir / "merger_inputs.jsonl", merger_rows)

    with start_service(
        name="merger",
        script_path="project/executors/serve_merger_vllm.sh",
        log_file=str(logs_dir / "merger_service.log"),
        port=args.merger_port,
        extra_env={
            "CUDA_VISIBLE_DEVICES": args.cuda_devices,
            "MERGER_MODEL_PATH": args.merger_model_path,
            "REASONING_PARSER": args.merger_reasoning_parser,
            "PORT": str(args.merger_port),
            "TENSOR_PARALLEL_SIZE": str(args.tensor_parallel_size),
            "MAX_MODEL_LEN": str(args.service_max_model_len),
            "GPU_MEMORY_UTILIZATION": str(args.service_gpu_memory_utilization),
            "MAX_NUM_SEQS": str(args.service_max_num_seqs),
            "MAX_NUM_BATCHED_TOKENS": str(args.service_max_num_batched_tokens),
            "DTYPE": args.dtype,
            "SERVED_MODEL_NAME": args.merger_served_model_name,
        },
    ):
        merger_results = parallel_collect(
            merger_rows,
            lambda row: _safe_merge_candidate(row, args),
            max_workers=args.merger_workers,
            label="merger_candidates",
            log_every=50,
        )
    write_jsonl(model_dir / "merger_results.jsonl", merger_results)
    merger_by_candidate = {row["candidate_id"]: row for row in merger_results}

    for candidate_id, record in sorted(candidate_records.items(), key=lambda item: item[0]):
        merged = merger_by_candidate.get(candidate_id)
        if not merged:
            if record["status"] not in {"planner_fatal", "solver_error", "unsafe_summary"}:
                record["status"] = "merger_missing"
                record["comparison_method"] = "merger_missing"
            continue
        record["status"] = merged["status"]
        record["final_answer_text"] = merged["final_answer_text"]
        record["extracted_answer"] = merged["extracted_answer"]
        record["final_correct"] = merged["final_correct"]
        record["comparison_method"] = merged["comparison_method"]

    finalized_rows = sorted(candidate_records.values(), key=lambda item: (item["dataset"], item["problem_id"], int(item["sample_index"])))
    write_jsonl(model_dir / "candidate_results.jsonl", finalized_rows)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    answer_keys: dict[tuple[str, str], Any] = {}
    for row in finalized_rows:
        key = (row["dataset"], row["problem_id"])
        grouped.setdefault(key, []).append(row)
        answer_keys[key] = row.get("answer_key")

    problem_results: list[dict[str, Any]] = []
    for (dataset, problem_id), samples in sorted(grouped.items()):
        problem_results.append(
            compare_text_samples(
                model_label="round1_pipeline",
                dataset=dataset,
                problem_id=problem_id,
                answer_key=answer_keys[(dataset, problem_id)],
                samples=samples,
                num_samples=args.num_samples,
                k_values=args.k_values,
            )
        )
    write_jsonl(model_dir / "problem_results.jsonl", problem_results)

    return {
        "model_label": "round1_pipeline",
        "problem_results": problem_results,
    }


def _safe_solve_branch(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    try:
        result = solve_branch_one(row, args)
        result["status"] = "ok"
        return result
    except Exception as exc:
        LOGGER.exception("Solver failed for candidate=%s branch=%s", row.get("candidate_id"), row.get("branch_id"))
        return {
            "problem_id": row["problem_id"],
            "candidate_id": row["candidate_id"],
            "branch_id": row["branch_id"],
            "branch_role": row.get("branch_role"),
            "branch_output_text": "",
            "branch_summary": "",
            "summary_source": "solver_error",
            "solver_attempts": 0,
            "extracted_answer": None,
            "status": "solver_error",
            "error": str(exc),
        }


def _safe_merge_candidate(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    try:
        return merge_candidate_one(row, args)
    except Exception as exc:
        LOGGER.exception("Merger failed for candidate=%s", row.get("candidate_id"))
        return {
            "candidate_id": row["candidate_id"],
            "final_answer_text": "",
            "extracted_answer": None,
            "final_correct": 0.0,
            "comparison_method": "merger_error",
            "status": f"merger_error: {exc}",
        }


def split_problem_results_by_dataset(problem_results: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in problem_results:
        grouped.setdefault(item["dataset"], []).append(item)
    return {key: sorted(value, key=lambda row: row["problem_id"]) for key, value in grouped.items()}


def build_model_summary(model_label: str, problem_results: list[dict[str, Any]], k_values: list[int]) -> dict[str, Any]:
    by_dataset = split_problem_results_by_dataset(problem_results)
    return {
        "model_label": model_label,
        "datasets": {name: summarize_problem_results(rows, k_values) for name, rows in by_dataset.items()},
        "overall": summarize_problem_results(problem_results, k_values),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate base direct QA vs round-1 planner/solver/merger pipeline on AIME pass@k.")
    parser.add_argument("--aime_files", default="test_AIME/AIME_2024.parquet,test_AIME/AIME_2025.parquet")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--base_model_path", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument("--solver_model_path", default="/root/autodl-tmp/models/Qwen3-4B-Thinking-2507")
    parser.add_argument("--merger_model_path", default=None)
    parser.add_argument("--planner_lora_path", default="outputs/full_thinking_5round_20260414_1935/round_1/planner")
    parser.add_argument("--solver_strategy", choices=["thinking", "instruct_legacy"], default="thinking")
    parser.add_argument("--reuse_base_direct", action="store_true")
    parser.add_argument("--skip_direct", action="store_true")
    parser.add_argument("--skip_pipeline", action="store_true")
    parser.add_argument("--cuda_devices", default="2,3")
    parser.add_argument("--tensor_parallel_size", type=int, default=2)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--num_samples", type=int, default=32)
    parser.add_argument("--k_values", default="3,8,32")
    parser.add_argument("--direct_workers", type=int, default=4)
    parser.add_argument("--planner_workers", type=int, default=4)
    parser.add_argument("--solver_workers", type=int, default=8)
    parser.add_argument("--merger_workers", type=int, default=8)
    parser.add_argument("--direct_max_tokens", type=int, default=4096)
    parser.add_argument("--planner_max_tokens", type=int, default=4096)
    parser.add_argument("--solver_max_tokens", type=int, default=8192)
    parser.add_argument("--solver_retry_max_tokens", type=int, default=12288)
    parser.add_argument("--merger_max_tokens", type=int, default=2048)
    parser.add_argument("--direct_temperature", type=float, default=0.7)
    parser.add_argument("--direct_top_p", type=float, default=0.95)
    parser.add_argument("--planner_temperature", type=float, default=0.8)
    parser.add_argument("--planner_top_p", type=float, default=0.95)
    parser.add_argument("--solver_temperature", type=float, default=0.0)
    parser.add_argument("--planner_budget", choices=["mid", "high"], default="mid")
    parser.add_argument("--solver_max_retries", type=int, default=3)
    parser.add_argument("--direct_timeout", type=int, default=900)
    parser.add_argument("--planner_timeout", type=int, default=900)
    parser.add_argument("--solver_timeout", type=int, default=300)
    parser.add_argument("--merger_timeout", type=int, default=300)
    parser.add_argument("--merger_reasoning_parser", default="")
    parser.add_argument("--service_max_model_len", type=int, default=16384)
    parser.add_argument("--service_gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--service_max_num_seqs", type=int, default=32)
    parser.add_argument("--service_max_num_batched_tokens", type=int, default=8192)
    parser.add_argument("--direct_port", type=int, default=8110)
    parser.add_argument("--planner_port", type=int, default=8111)
    parser.add_argument("--solver_port", type=int, default=8112)
    parser.add_argument("--merger_port", type=int, default=8113)
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.skip_direct and args.skip_pipeline:
        raise ValueError("At least one of direct or pipeline evaluation must run.")
    args.k_values = [int(item.strip()) for item in str(args.k_values).split(",") if item.strip()]
    args.merger_model_path = args.merger_model_path or args.base_model_path
    args.direct_api_base = f"http://127.0.0.1:{args.direct_port}/v1"
    args.planner_api_base = f"http://127.0.0.1:{args.planner_port}/v1"
    args.solver_api_base = f"http://127.0.0.1:{args.solver_port}/v1"
    args.merger_api_base = f"http://127.0.0.1:{args.merger_port}/v1"
    args.direct_served_model_name = "aime_direct"
    args.planner_served_model_name = "aime_planner"
    args.solver_served_model_name = "aime_solver"
    args.merger_served_model_name = "aime_merger"

    output_root = build_output_root(args)
    ensure_dir(output_root)
    setup_logging(log_file=args.log_file or str(output_root / "eval.log"), force=True)

    problems: list[dict[str, Any]] = []
    for file_path in [item.strip() for item in str(args.aime_files).split(",") if item.strip()]:
        problems.extend(load_aime_rows(file_path))
    problems = sorted(problems, key=lambda item: (item["dataset"], item["problem_id"]))
    LOGGER.info("Loaded %d AIME problems from %s", len(problems), args.aime_files)
    LOGGER.info(
        "Eval config | base_model=%s | solver_model=%s | solver_strategy=%s | merger_model=%s | planner_lora=%s | num_samples=%d | direct_max_tokens=%d | merger_max_tokens=%d",
        args.base_model_path,
        args.solver_model_path,
        args.solver_strategy,
        args.merger_model_path,
        args.planner_lora_path,
        args.num_samples,
        args.direct_max_tokens,
        args.merger_max_tokens,
    )

    logs_dir = ensure_dir(output_root / "service_logs")
    base_direct_problem_results = output_root / "base_direct" / "problem_results.jsonl"
    direct_result: dict[str, Any] | None = None
    if args.reuse_base_direct and base_direct_problem_results.exists():
        LOGGER.info("Reusing existing base_direct results from %s", base_direct_problem_results)
        direct_result = {
            "model_label": "base_direct",
            "problem_results": read_jsonl(base_direct_problem_results),
        }
    elif not args.skip_direct:
        with start_service(
            name="direct",
            script_path="project/executors/serve_merger_vllm.sh",
            log_file=str(logs_dir / "direct_service.log"),
            port=args.direct_port,
            extra_env={
                "CUDA_VISIBLE_DEVICES": args.cuda_devices,
                "MODEL_PATH": args.base_model_path,
                "PORT": str(args.direct_port),
                "TENSOR_PARALLEL_SIZE": str(args.tensor_parallel_size),
                "MAX_MODEL_LEN": str(args.service_max_model_len),
                "GPU_MEMORY_UTILIZATION": str(args.service_gpu_memory_utilization),
                "MAX_NUM_SEQS": str(args.service_max_num_seqs),
                "MAX_NUM_BATCHED_TOKENS": str(args.service_max_num_batched_tokens),
                "DTYPE": args.dtype,
                "SERVED_MODEL_NAME": args.direct_served_model_name,
            },
        ):
            direct_result = evaluate_direct(problems, args, output_root)
    else:
        LOGGER.info("Skipping direct evaluation.")

    pipeline_result: dict[str, Any] | None = None
    if not args.skip_pipeline:
        pipeline_result = evaluate_pipeline(problems, args, output_root, logs_dir)
    else:
        LOGGER.info("Skipping planner/solver/merger pipeline evaluation.")

    model_summaries: list[dict[str, Any]] = []
    if direct_result is not None:
        model_summaries.append(build_model_summary(direct_result["model_label"], direct_result["problem_results"], args.k_values))
    if pipeline_result is not None:
        model_summaries.append(build_model_summary(pipeline_result["model_label"], pipeline_result["problem_results"], args.k_values))
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "num_samples_per_problem": args.num_samples,
        "k_values": args.k_values,
        "models": model_summaries,
    }
    summary_json = output_root / "summary.json"
    summary_md = output_root / "summary.md"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown_summary(str(summary_md), summary, args.k_values)
    LOGGER.info("Wrote summary to %s and %s", summary_json, summary_md)


if __name__ == "__main__":
    main()
