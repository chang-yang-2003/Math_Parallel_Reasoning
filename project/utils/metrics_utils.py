from __future__ import annotations

import argparse
import json
from typing import Any


def clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def accuracy(targets: list[int], preds: list[int]) -> float:
    if not targets:
        return 0.0
    return sum(int(t == p) for t, p in zip(targets, preds)) / len(targets)


def mse(targets: list[float], preds: list[float]) -> float:
    if not targets:
        return 0.0
    return sum((float(t) - float(p)) ** 2 for t, p in zip(targets, preds)) / len(targets)


def mae(targets: list[float], preds: list[float]) -> float:
    if not targets:
        return 0.0
    return sum(abs(float(t) - float(p)) for t, p in zip(targets, preds)) / len(targets)


def precision_recall_f1(targets: list[int], preds: list[int]) -> dict[str, float]:
    tp = sum(1 for t, p in zip(targets, preds) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(targets, preds) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(targets, preds) if t == 1 and p == 0)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def per_key_mae(targets: list[dict[str, Any]], preds: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in keys:
        t_values = [float(item.get(key, 0.0)) for item in targets]
        p_values = [float(item.get(key, 0.0)) for item in preds]
        result[key] = mae(t_values, p_values)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute simple metrics from JSON arrays.")
    parser.add_argument("--targets", required=True, help="JSON list of numbers.")
    parser.add_argument("--preds", required=True, help="JSON list of numbers.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    targets = json.loads(args.targets)
    preds = json.loads(args.preds)
    print(json.dumps({"accuracy": accuracy(targets, preds), "mae": mae(targets, preds), "mse": mse(targets, preds)}, indent=2))


if __name__ == "__main__":
    main()

