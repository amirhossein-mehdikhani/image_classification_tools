"""Evaluate an image classification checkpoint on test split."""

from __future__ import annotations

import argparse
from typing import Any, Dict

from src.pipeline import run_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate checkpoint on test split")
    parser.add_argument("--config", type=str, default="configs/config.json", help="Path to config JSON")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file")
    parser.add_argument("--output-dir", type=str, default=None, help="Output folder for test artifacts")
    parser.add_argument("--batch-size", type=int, default=None, help="Override evaluation batch size")
    parser.add_argument("--device", type=str, default=None, help="Override runtime device")
    return parser.parse_args()


def build_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "train.batch_size": args.batch_size,
        "runtime.device": args.device,
    }


def main() -> None:
    args = parse_args()
    run_test(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        overrides=build_overrides(args),
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
