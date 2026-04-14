from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from project.utils.io_utils import copy_or_replace
from project.utils.logging_utils import get_logger, setup_logging


LOGGER = get_logger("project.pipeline.save_round_artifacts")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Copy or snapshot round artifacts into outputs/round_{i}/.")
    parser.add_argument("--round_id", type=int, required=True)
    parser.add_argument("--planner_src", required=True)
    parser.add_argument("--verifier_src", required=True)
    parser.add_argument("--metrics_files", default="")
    parser.add_argument("--log_files", default="")
    parser.add_argument("--output_root", default="outputs")
    parser.add_argument("--manifest_file", default=None)
    parser.add_argument("--log_file", default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(log_file=args.log_file, force=True)
    round_root = Path(args.output_root) / f"round_{args.round_id}"
    planner_dst = round_root / "planner"
    verifier_dst = round_root / "verifier"
    metrics_dst = round_root / "metrics"
    logs_dst = round_root / "logs"

    copy_or_replace(args.planner_src, planner_dst)
    copy_or_replace(args.verifier_src, verifier_dst)
    metrics_dst.mkdir(parents=True, exist_ok=True)
    logs_dst.mkdir(parents=True, exist_ok=True)

    metrics_files = [item for item in args.metrics_files.split(",") if item]
    for metric_file in metrics_files:
        copy_or_replace(metric_file, metrics_dst / Path(metric_file).name)

    log_files = [item for item in args.log_files.split(",") if item]
    for log_file in log_files:
        copy_or_replace(log_file, logs_dst / Path(log_file).name)

    manifest = {
        "round_id": args.round_id,
        "planner_src": args.planner_src,
        "verifier_src": args.verifier_src,
        "planner_dst": str(planner_dst),
        "verifier_dst": str(verifier_dst),
        "metrics_files": metrics_files,
        "log_files": log_files,
    }
    manifest_file = args.manifest_file or str(round_root / "manifest.json")
    Path(manifest_file).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Saved round artifacts to %s", round_root)

    # Mid-tier checkpoint policy: the planner LoRA we just copied into
    # outputs/round_N/planner/ is the authoritative deliverable. runtime/planner_checkpoint
    # is scratch (FSDP shards already pruned by run_planner_grpo_round.sh; only
    # final_adapter remains, duplicating outputs/round_N/planner/) so drop it.
    # runtime/verifier_checkpoint is KEPT because it contains mid-round SFT
    # intermediates (checkpoint-200, checkpoint-400, ...) valuable for verifier
    # learning-trajectory analysis.
    # Disable via KEEP_ROUND_RUNTIME_CHECKPOINTS=1.
    if os.environ.get("KEEP_ROUND_RUNTIME_CHECKPOINTS", "0") != "1":
        planner_src_path = Path(args.planner_src)
        planner_ckpt_root = (
            planner_src_path.parent
            if planner_src_path.name == "final_adapter"
            else planner_src_path
        )
        try:
            same = planner_ckpt_root.resolve() == planner_dst.resolve()
        except OSError:
            same = False
        if (
            not same
            and planner_ckpt_root.exists()
            and planner_ckpt_root.is_dir()
        ):
            shutil.rmtree(planner_ckpt_root)
            LOGGER.info("Pruned runtime planner checkpoint dir %s", planner_ckpt_root)


if __name__ == "__main__":
    main()

