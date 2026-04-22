"""Run inference on a single image or folder."""

from __future__ import annotations

import argparse
from typing import Any, Dict

from src.pipeline import run_inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for image classification")
    parser.add_argument("--config", type=str, default="configs/config.json", help="Path to config JSON")
    parser.add_argument("--input", type=str, required=True, help="Input image file or folder path")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file")
    parser.add_argument("--output-dir", type=str, default=None, help="Output folder for inference artifacts")
    parser.add_argument("--top-k", type=int, default=None, help="Override inference top-k")
    parser.add_argument("--device", type=str, default=None, help="Override runtime device")
    return parser.parse_args()


def build_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "inference.top_k": args.top_k,
        "runtime.device": args.device,
    }


def main() -> None:
    args = parse_args()
    run_inference(
        input_path=args.input,
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        overrides=build_overrides(args),
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
