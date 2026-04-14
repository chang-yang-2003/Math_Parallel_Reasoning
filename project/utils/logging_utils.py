from __future__ import annotations

import argparse
import logging
import os
import sys


def setup_logging(level: str = "INFO", log_file: str | None = None, force: bool = False) -> None:
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
        force=force,
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Initialize project logging and emit a test message.")
    parser.add_argument("--level", default="INFO")
    parser.add_argument("--log_file", default=None)
    parser.add_argument("--message", default="logging is configured")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    setup_logging(level=args.level, log_file=args.log_file, force=True)
    logger = get_logger("project.utils.logging_utils")
    logger.info(args.message)


if __name__ == "__main__":
    main()

