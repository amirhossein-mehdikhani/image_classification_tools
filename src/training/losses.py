"""Loss function builders."""

from __future__ import annotations

from typing import Any, Mapping

import torch.nn as nn


def build_loss(loss_cfg: Mapping[str, Any]) -> nn.Module:
    """Construct loss module from config."""
    loss_name = str(loss_cfg.get("name", "cross_entropy")).lower()

    if loss_name == "cross_entropy":
        label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    raise ValueError(f"Unsupported loss function: {loss_name}")
