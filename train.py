"""Train an image classification model."""

from __future__ import annotations

import argparse
from typing import Any, Dict

from src.pipeline import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train image classification model")
    parser.add_argument("--config", type=str, default="configs/config.json", help="Path to config JSON")
    parser.add_argument("--dataset-root", type=str, default=None, help="Override dataset root")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output root directory")
    parser.add_argument("--backbone", type=str, default=None, help="Override model backbone")
    parser.add_argument("--num-classes", type=int, default=None, help="Override number of classes")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--device", type=str, default=None, help="Override runtime device")
    parser.add_argument("--resume", type=str, default=None, help="Resume checkpoint path")
    return parser.parse_args()


def build_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "dataset.root": args.dataset_root,
        "output.root": args.output_dir,
        "model.backbone": args.backbone,
        "model.num_classes": args.num_classes,
        "train.epochs": args.epochs,
        "train.batch_size": args.batch_size,
        "optimizer.lr": args.lr,
        "runtime.device": args.device,
        "train.resume_from": args.resume,
    }


def main() -> None:
    args = parse_args()
    run_training(config_path=args.config, overrides=build_overrides(args))


if __name__ == "__main__":
    main()
