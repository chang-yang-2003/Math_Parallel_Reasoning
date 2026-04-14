from __future__ import annotations

import argparse
import json
from typing import Any

from project.verifier.verifier_schema import clip, compute_scalar_components


def aggregate_reward(
    fatal: int,
    dim_scores: dict[str, Any],
    hack_flags: dict[str, Any],
    scalar_score: float | None = None,
) -> dict[str, float]:
    components = compute_scalar_components(fatal=fatal, dim_scores=dim_scores, hack_flags=hack_flags)
    aggregate_scalar = float(components["scalar_score"])
    resolved_scalar = aggregate_scalar if scalar_score is None else clip(float(scalar_score), 0.0, 1.0)
    reward = -1.0 if int(fatal) else clip(2.0 * resolved_scalar - 1.0, -1.0, 1.0)
    return {
        "fatal": float(int(fatal)),
        "S": float(components["S"]),
        "P": float(components["P"]),
        "aggregate_scalar_score": aggregate_scalar,
        "resolved_scalar_score": resolved_scalar,
        "reward": reward,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate verifier outputs into a scalar reward.")
    parser.add_argument("--fatal", type=int, required=True)
    parser.add_argument("--dim_scores_json", required=True)
    parser.add_argument("--hack_flags_json", required=True)
    parser.add_argument("--scalar_score", type=float, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    result = aggregate_reward(
        args.fatal,
        json.loads(args.dim_scores_json),
        json.loads(args.hack_flags_json),
        scalar_score=args.scalar_score,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

