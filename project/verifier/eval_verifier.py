from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from project.utils.logging_utils import get_logger, setup_logging
from project.utils.metrics_utils import accuracy, mse, per_key_mae, precision_recall_f1
from project.verifier.infer_verifier import run_local, run_server
from project.verifier.verifier_schema import HACK_FLAGS, RUBRIC_DIMENSIONS


LOGGER = get_logger("project.verifier.eval_verifier")


def write_markdown(path: str, metrics: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Verifier Evaluation",
        "",
        f"- fatal accuracy: {metrics['fatal_accuracy']:.4f}",
        f"- scalar_score mse: {metrics['scalar_mse']:.6f}",
        "",
        "## Dim Score MAE",
    ]
    for key, value in metrics["dim_mae"].items():
        lines.append(f"- {key}: {value:.4f}")
    lines.append("")
    lines.append("## Hack Flag F1")
    for key, value in metrics["hack_f1"].items():
        lines.append(f"- {key}: precision={value['precision']:.4f}, recall={value['recall']:.4f}, f1={value['f1']:.4f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_eval_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    eval_records: list[dict[str, Any]] = []
    for row in rows:
        eval_records.append(
            {
                "problem_id": row.get("problem_id"),
                "candidate_id": row.get("candidate_id"),
                "original_problem": row["original_problem"],
                "candidate_plan": json.loads(row["candidate_plan_json"]),
            }
        )
    return eval_records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the verifier on a validation parquet file.")
    parser.add_argument("--val_file", default="data/processed/verifier_val.parquet")
    parser.add_argument("--mode", choices=["local", "server"], default="local")
    parser.add_argument("--model_path", default="/root/autodl-tmp/models/qwen3-4b-instruct")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--api_base", default="http://127.0.0.1:8101/v1")
    parser.add_argument("--served_model_name", default="verifier")
    parser.add_argument("--output_json", default="verifier/eval/latest_metrics.json")
    parser.add_argument("--output_md", default="verifier/eval/latest_metrics.md")
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    rows = pd.read_parquet(args.val_file).to_dict(orient="records")
    records = build_eval_records(rows)
    if args.mode == "server":
        predictions = run_server(records, api_base=args.api_base, model_name=args.served_model_name, max_tokens=args.max_tokens, temperature=0.0)
    else:
        predictions = run_local(records, model_path=args.model_path, adapter_path=args.adapter_path, max_tokens=args.max_tokens, temperature=0.0, dtype=args.dtype)

    gold_payloads = [json.loads(row["gold_output_json"]) for row in rows]
    pred_payloads = [prediction.get("verifier_output", {}) for prediction in predictions]

    fatal_accuracy = accuracy(
        [int(item.get("fatal", 0) or 0) for item in gold_payloads],
        [int(item.get("fatal", 0) or 0) for item in pred_payloads],
    )
    dim_mae = per_key_mae(
        [item.get("dim_scores", {}) for item in gold_payloads],
        [item.get("dim_scores", {}) for item in pred_payloads],
        RUBRIC_DIMENSIONS,
    )
    hack_f1 = {
        key: precision_recall_f1(
            [int(item.get("hack_flags", {}).get(key, 0) or 0) for item in gold_payloads],
            [int(item.get("hack_flags", {}).get(key, 0) or 0) for item in pred_payloads],
        )
        for key in HACK_FLAGS
    }
    scalar_mse = mse(
        [float(item.get("scalar_score", 0.0) or 0.0) for item in gold_payloads],
        [float(item.get("scalar_score", 0.0) or 0.0) for item in pred_payloads],
    )
    metrics = {
        "num_examples": len(rows),
        "fatal_accuracy": fatal_accuracy,
        "dim_mae": dim_mae,
        "hack_f1": hack_f1,
        "scalar_mse": scalar_mse,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(args.output_md, metrics)
    LOGGER.info("Wrote verifier metrics to %s and %s", args.output_json, args.output_md)


if __name__ == "__main__":
    main()

