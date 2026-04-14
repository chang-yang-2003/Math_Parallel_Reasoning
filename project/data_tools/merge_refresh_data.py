from __future__ import annotations

import argparse
import random

from project.utils.io_utils import read_jsonl, write_jsonl
from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.data_tools.merge_refresh_data")


def sample_rows(rows: list[dict], limit: int, seed: int) -> list[dict]:
    if limit >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    return [rows[index] for index in indices[:limit]]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge bootstrap and refresh verifier data with a fixed replay ratio.")
    parser.add_argument("--bootstrap_file", default="data/processed/verifier_bootstrap.jsonl")
    parser.add_argument("--refresh_file", required=True)
    parser.add_argument("--refresh_pairwise_file", default=None)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--output_pairwise_file", default=None)
    parser.add_argument("--old_ratio", type=float, default=0.6)
    parser.add_argument("--new_ratio", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    bootstrap_rows = read_jsonl(args.bootstrap_file)
    refresh_rows = read_jsonl(args.refresh_file)
    if not refresh_rows:
        write_jsonl(args.output_file, bootstrap_rows)
        LOGGER.info("Refresh set empty; copied bootstrap rows to %s", args.output_file)
        return
    bootstrap_target = int(len(refresh_rows) * (args.old_ratio / max(args.new_ratio, 1e-8)))
    sampled_bootstrap = sample_rows(bootstrap_rows, bootstrap_target, args.seed)
    merged_rows = sampled_bootstrap + refresh_rows
    write_jsonl(args.output_file, merged_rows)
    LOGGER.info(
        "Merged verifier data: bootstrap=%d sampled=%d refresh=%d total=%d",
        len(bootstrap_rows),
        len(sampled_bootstrap),
        len(refresh_rows),
        len(merged_rows),
    )
    if args.refresh_pairwise_file and args.output_pairwise_file:
        pair_rows = read_jsonl(args.refresh_pairwise_file)
        write_jsonl(args.output_pairwise_file, pair_rows)
        LOGGER.info("Copied %d refresh pairwise rows to %s", len(pair_rows), args.output_pairwise_file)


if __name__ == "__main__":
    main()

