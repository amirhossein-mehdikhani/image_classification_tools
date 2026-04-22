"""Optimizer builders."""

from __future__ import annotations

from typing import Any, Mapping

import torch.optim as optim
from torch.nn import Module


def build_optimizer(model: Module, optimizer_cfg: Mapping[str, Any]) -> optim.Optimizer:
    """Construct optimizer from config."""
    name = str(optimizer_cfg.get("name", "adamw")).lower()
    lr = float(optimizer_cfg["lr"])
    weight_decay = float(optimizer_cfg.get("weight_decay", 0.0))
    params = [p for p in model.parameters() if p.requires_grad]

    if name == "sgd":
        return optim.SGD(
            params,
            lr=lr,
            momentum=float(optimizer_cfg.get("momentum", 0.9)),
            weight_decay=weight_decay,
            nesterov=bool(optimizer_cfg.get("nesterov", False)),
        )

    if name == "adam":
        betas = optimizer_cfg.get("betas", [0.9, 0.999])
        return optim.Adam(params, lr=lr, weight_decay=weight_decay, betas=tuple(betas))

    if name == "adamw":
        betas = optimizer_cfg.get("betas", [0.9, 0.999])
        return optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=tuple(betas))

    if name == "rmsprop":
        return optim.RMSprop(
            params,
            lr=lr,
            momentum=float(optimizer_cfg.get("momentum", 0.9)),
            weight_decay=weight_decay,
            alpha=float(optimizer_cfg.get("alpha", 0.99)),
        )

    raise ValueError(f"Unsupported optimizer: {name}")
