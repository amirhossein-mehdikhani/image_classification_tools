"""Backbone factory for torchvision classification models."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
import torchvision.models as tv_models

SUPPORTED_BACKBONES = {
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "efficientnet_b0",
    "efficientnet_b3",
    "mobilenet_v3_large",
    "densenet121",
    "vit_b_16",
    "convnext_tiny",
}


def _resolve_weights(backbone: str, pretrained: bool) -> Any:
    if not pretrained:
        return None

    try:
        weights_enum = tv_models.get_model_weights(backbone)
        return weights_enum.DEFAULT
    except Exception:
        return None


def _replace_last_linear(module: nn.Module, num_classes: int) -> None:
    for name, child in reversed(list(module.named_children())):
        if isinstance(child, nn.Linear):
            setattr(module, name, nn.Linear(child.in_features, num_classes))
            return
        if isinstance(child, nn.Sequential):
            seq_items = list(child.children())
            for idx in range(len(seq_items) - 1, -1, -1):
                if isinstance(seq_items[idx], nn.Linear):
                    seq_items[idx] = nn.Linear(seq_items[idx].in_features, num_classes)
                    setattr(module, name, nn.Sequential(*seq_items))
                    return
    raise ValueError("Could not locate a linear classification head to replace.")


def create_model(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Instantiate and adapt a torchvision model for classification."""
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone `{backbone}`.")

    weights = _resolve_weights(backbone, pretrained)
    model = tv_models.get_model(backbone, weights=weights)

    if backbone.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif backbone.startswith("efficientnet"):
        _replace_last_linear(model.classifier, num_classes)
    elif backbone == "mobilenet_v3_large":
        _replace_last_linear(model.classifier, num_classes)
    elif backbone == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif backbone == "vit_b_16":
        if hasattr(model.heads, "head"):
            model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        else:
            _replace_last_linear(model.heads, num_classes)
    elif backbone == "convnext_tiny":
        _replace_last_linear(model.classifier, num_classes)
    else:
        raise ValueError(f"Backbone replacement rules missing for `{backbone}`.")

    return model
