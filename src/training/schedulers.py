"""Scheduler builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch.optim as optim
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau


@dataclass
class SchedulerBundle:
    """Container for scheduler and step behavior."""

    scheduler: LRScheduler | ReduceLROnPlateau | None
    step_per_batch: bool
    requires_metric: bool


def build_scheduler(
    optimizer: optim.Optimizer,
    scheduler_cfg: Mapping[str, Any],
    epochs: int,
    steps_per_epoch: int,
) -> SchedulerBundle:
    """Build scheduler and indicate stepping behavior."""
    name = str(scheduler_cfg.get("name", "none")).lower()

    if name == "none":
        return SchedulerBundle(scheduler=None, step_per_batch=False, requires_metric=False)

    if name == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(scheduler_cfg.get("step_size", 10)),
            gamma=float(scheduler_cfg.get("gamma", 0.1)),
        )
        return SchedulerBundle(scheduler=scheduler, step_per_batch=False, requires_metric=False)

    if name == "multistep":
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=list(scheduler_cfg.get("milestones", [10, 20])),
            gamma=float(scheduler_cfg.get("gamma", 0.1)),
        )
        return SchedulerBundle(scheduler=scheduler, step_per_batch=False, requires_metric=False)

    if name == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(scheduler_cfg.get("T_max", epochs)),
            eta_min=float(scheduler_cfg.get("eta_min", 1e-6)),
        )
        return SchedulerBundle(scheduler=scheduler, step_per_batch=False, requires_metric=False)

    if name == "reduce_on_plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(scheduler_cfg.get("mode", "max")),
            factor=float(scheduler_cfg.get("factor", 0.5)),
            patience=int(scheduler_cfg.get("patience", 2)),
            threshold=float(scheduler_cfg.get("threshold", 1e-4)),
        )
        return SchedulerBundle(scheduler=scheduler, step_per_batch=False, requires_metric=True)

    if name == "onecycle":
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(scheduler_cfg.get("max_lr", scheduler_cfg.get("lr", 1e-3))),
            epochs=epochs,
            steps_per_epoch=max(1, steps_per_epoch),
            pct_start=float(scheduler_cfg.get("pct_start", 0.3)),
        )
        return SchedulerBundle(scheduler=scheduler, step_per_batch=True, requires_metric=False)

    raise ValueError(f"Unsupported scheduler: {name}")
