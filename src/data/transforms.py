"""Data augmentation and preprocessing transforms."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torchvision import transforms


class MinMaxNormalize:
    """Per-image min-max normalization for tensor inputs."""

    def __init__(self, eps: float = 1e-6, output_range: str = "zero_one") -> None:
        self.eps = float(eps)
        self.output_range = output_range

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        min_vals = tensor.amin(dim=(1, 2), keepdim=True)
        max_vals = tensor.amax(dim=(1, 2), keepdim=True)
        scale = (max_vals - min_vals).clamp_min(self.eps)
        normalized = (tensor - min_vals) / scale

        if self.output_range == "neg_one_one":
            normalized = (normalized * 2.0) - 1.0

        return normalized


def _build_normalization_transform(dataset_cfg: Mapping[str, Any]):
    """Build normalization transform from dataset normalization config."""
    norm_cfg = dataset_cfg.get("normalization", {})
    method = str(norm_cfg.get("method", "imagenet")).lower()
    eps = float(norm_cfg.get("eps", 1e-6))

    if method == "none":
        return None
    if method == "imagenet":
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        return transforms.Normalize(mean=mean, std=std)
    if method == "zero_center":
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
        return transforms.Normalize(mean=mean, std=std)
    if method in {"minmax", "minmax_0_1"}:
        return MinMaxNormalize(eps=eps, output_range="zero_one")
    if method in {"minmax_neg1_pos1", "minmax_-1_1"}:
        return MinMaxNormalize(eps=eps, output_range="neg_one_one")
    if method == "custom":
        mean = norm_cfg["mean"]
        std = norm_cfg["std"]
        return transforms.Normalize(mean=mean, std=std)

    raise ValueError(f"Unsupported normalization method: {method}")


def build_train_transform(
    dataset_cfg: Mapping[str, Any],
    augmentation_cfg: Mapping[str, Any],
    input_size: int,
):
    """Create training transform pipeline from configuration."""
    augmentation_enabled = bool(augmentation_cfg.get("enabled", True))
    normalization_transform = _build_normalization_transform(dataset_cfg)

    train_cfg = augmentation_cfg.get("train", {})
    ops = []

    if not augmentation_enabled:
        ops.extend(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
            ]
        )
        if normalization_transform is not None:
            ops.append(normalization_transform)
        return transforms.Compose(ops)

    rrc_cfg = train_cfg.get("random_resized_crop", {})
    if rrc_cfg.get("enabled", True):
        ops.append(
            transforms.RandomResizedCrop(
                size=input_size,
                scale=tuple(rrc_cfg.get("scale", [0.8, 1.0])),
            )
        )
    else:
        ops.append(transforms.Resize((input_size, input_size)))

    hflip_cfg = train_cfg.get("horizontal_flip", {})
    if hflip_cfg.get("enabled", False):
        ops.append(transforms.RandomHorizontalFlip(p=float(hflip_cfg.get("p", 0.5))))

    vflip_cfg = train_cfg.get("vertical_flip", {})
    if vflip_cfg.get("enabled", False):
        ops.append(transforms.RandomVerticalFlip(p=float(vflip_cfg.get("p", 0.1))))

    rotation_cfg = train_cfg.get("random_rotation", {})
    if rotation_cfg.get("enabled", False):
        ops.append(transforms.RandomRotation(degrees=float(rotation_cfg.get("degrees", 10))))

    jitter_cfg = train_cfg.get("color_jitter", {})
    if jitter_cfg.get("enabled", False):
        ops.append(
            transforms.ColorJitter(
                brightness=float(jitter_cfg.get("brightness", 0.0)),
                contrast=float(jitter_cfg.get("contrast", 0.0)),
                saturation=float(jitter_cfg.get("saturation", 0.0)),
                hue=float(jitter_cfg.get("hue", 0.0)),
            )
        )

    ops.append(transforms.ToTensor())
    if normalization_transform is not None:
        ops.append(normalization_transform)

    return transforms.Compose(ops)


def build_eval_transform(
    dataset_cfg: Mapping[str, Any],
    augmentation_cfg: Mapping[str, Any],
    input_size: int,
):
    """Create validation/test/inference transform pipeline."""
    normalization_transform = _build_normalization_transform(dataset_cfg)

    eval_cfg = augmentation_cfg.get("eval", {})
    resize_raw = eval_cfg.get("resize")
    center_crop_raw = eval_cfg.get("center_crop")
    resize_size = int(resize_raw) if resize_raw is not None else max(input_size, 256)
    center_crop_size = int(center_crop_raw) if center_crop_raw is not None else input_size

    ops = [
        transforms.Resize(resize_size),
        transforms.CenterCrop(center_crop_size),
        transforms.ToTensor(),
    ]
    if normalization_transform is not None:
        ops.append(normalization_transform)

    return transforms.Compose(ops)
