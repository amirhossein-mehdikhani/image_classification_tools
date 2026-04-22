"""Checkpoint save/load utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Mapping

import torch


class CheckpointManager:
    """Manage latest and best checkpoint persistence."""

    def __init__(
        self,
        output_dir: str | Path,
        save_frequency: int = 1,
        save_best: bool = True,
        monitor: str = "accuracy",
        mode: str = "max",
        logger: logging.Logger | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # 0 disables periodic epoch checkpoints and keeps only latest/best files.
        self.save_frequency = max(0, int(save_frequency))
        self.save_best = bool(save_best)
        self.monitor = monitor
        self.mode = mode
        self.logger = logger
        self.best_score = float("-inf") if mode == "max" else float("inf")

    @property
    def latest_path(self) -> Path:
        return self.output_dir / "latest_checkpoint.pth"

    @property
    def best_path(self) -> Path:
        return self.output_dir / "best_model.pth"

    def _is_improved(self, score: float) -> bool:
        if self.mode == "max":
            return score > self.best_score
        return score < self.best_score

    def save(self, epoch: int, checkpoint_state: Mapping[str, Any], monitor_score: float) -> bool:
        """Save latest checkpoint and update best checkpoint if improved."""
        state = dict(checkpoint_state)
        state["best_score"] = self.best_score

        torch.save(state, self.latest_path)

        if self.save_frequency > 0 and epoch % self.save_frequency == 0:
            torch.save(state, self.output_dir / f"checkpoint_epoch_{epoch:03d}.pth")

        improved = False
        if self.save_best and self._is_improved(monitor_score):
            self.best_score = monitor_score
            state["best_score"] = self.best_score
            torch.save(state, self.best_path)
            improved = True
            if self.logger:
                self.logger.info(
                    "New best checkpoint saved: metric(%s)=%.6f", self.monitor, monitor_score
                )

        return improved


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    """Load checkpoint dictionary."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return torch.load(ckpt_path, map_location=map_location)
