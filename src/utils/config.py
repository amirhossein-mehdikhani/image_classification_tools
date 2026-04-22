"""Configuration loading and validation utilities."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional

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

SUPPORTED_OPTIMIZERS = {"sgd", "adam", "adamw", "rmsprop"}
SUPPORTED_SCHEDULERS = {"none", "step", "multistep", "cosine", "reduce_on_plateau", "onecycle"}
SUPPORTED_DEVICES = {"auto", "cpu", "cuda", "mps"}
SUPPORTED_NORMALIZATION_METHODS = {
    "imagenet",
    "custom",
    "none",
    "zero_center",
    "minmax",
    "minmax_0_1",
    "minmax_neg1_pos1",
    "minmax_-1_1",
}


class ConfigError(ValueError):
    """Raised when configuration is invalid."""


DEFAULT_CONFIG: Dict[str, Any] = {
    "dataset": {
        "root": "input_root",
        "train_split": "train",
        "val_split": "val",
        "test_split": "test",
        "input_size": 224,
        "normalization": {
            "method": "imagenet",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "eps": 1e-6,
        },
        "image_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".webp"],
    },
    "output": {
        "root": "outputs",
        "experiment_name": "baseline",
        "timestamped": True,
    },
    "model": {
        "backbone": "resnet18",
        "num_classes": None,
        "pretrained": True,
    },
    "runtime": {
        "device": "auto",
        "seed": 42,
        "deterministic": False,
    },
    "train": {
        "epochs": 20,
        "batch_size": 32,
        "num_workers": 4,
        "pin_memory": True,
        "mixed_precision": True,
        "log_interval": 20,
        "resume_from": "",
        "gradient_clipping": {
            "enabled": False,
            "max_norm": 1.0,
        },
        "early_stopping": {
            "enabled": True,
            "patience": 8,
            "min_delta": 0.0,
            "monitor": "accuracy",
            "mode": "max",
        },
        "loss": {
            "name": "cross_entropy",
            "label_smoothing": 0.0,
        },
    },
    "optimizer": {
        "name": "adamw",
        "lr": 3e-4,
        "weight_decay": 1e-2,
        "momentum": 0.9,
        "betas": [0.9, 0.999],
    },
    "scheduler": {
        "name": "cosine",
        "T_max": 20,
        "eta_min": 1e-6,
        "step_size": 10,
        "gamma": 0.1,
        "milestones": [15, 25],
        "factor": 0.5,
        "patience": 2,
        "max_lr": 3e-4,
    },
    "augmentation": {
        "enabled": True,
        "train": {
            "random_resized_crop": {
                "enabled": True,
                "scale": [0.8, 1.0],
            },
            "horizontal_flip": {
                "enabled": True,
                "p": 0.5,
            },
            "vertical_flip": {
                "enabled": False,
                "p": 0.1,
            },
            "random_rotation": {
                "enabled": False,
                "degrees": 10,
            },
            "color_jitter": {
                "enabled": False,
                "brightness": 0.2,
                "contrast": 0.2,
                "saturation": 0.2,
                "hue": 0.1,
            },
        },
        "eval": {
            "resize": None,
            "center_crop": None,
        },
    },
    "evaluation": {
        "top_k": [1, 5],
        "average": "macro",
        "zero_division": 0,
        "save_confusion_matrix": True,
    },
    "inference": {
        "top_k": 5,
        "batch_size": 32,
    },
    "logging": {
        "level": "INFO",
        "save_to_file": True,
    },
    "checkpoint": {
        "save_frequency": 1,
        "save_best": True,
        "monitor": "accuracy",
        "mode": "max",
    },
}


def deep_update(base: MutableMapping[str, Any], updates: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """Recursively update dictionary values."""
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), MutableMapping):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def set_by_dotted_key(config: MutableMapping[str, Any], dotted_key: str, value: Any) -> None:
    """Set nested config value from dotted key path."""
    parts = dotted_key.split(".")
    target: MutableMapping[str, Any] = config
    for part in parts[:-1]:
        if part not in target or not isinstance(target[part], MutableMapping):
            target[part] = {}
        target = target[part]
    target[parts[-1]] = value


def _resolve_path(path_value: str, anchor_dir: Path) -> str:
    candidate = Path(path_value)
    if candidate.is_absolute():
        return str(candidate)
    return str((anchor_dir / candidate).resolve())


def _ensure_positive_int(value: Any, key: str) -> None:
    if not isinstance(value, int) or value <= 0:
        raise ConfigError(f"`{key}` must be a positive integer. Received: {value}")


def _ensure_non_negative_int(value: Any, key: str) -> None:
    if not isinstance(value, int) or value < 0:
        raise ConfigError(f"`{key}` must be a non-negative integer. Received: {value}")


def _ensure_non_negative_float(value: Any, key: str) -> None:
    if not isinstance(value, (int, float)) or value < 0:
        raise ConfigError(f"`{key}` must be a non-negative number. Received: {value}")


def _ensure_float_triplet(value: Any, key: str, strictly_positive: bool = False) -> None:
    if not isinstance(value, list) or len(value) != 3:
        raise ConfigError(f"`{key}` must be a list of 3 numeric values.")
    for idx, item in enumerate(value):
        if not isinstance(item, (int, float)):
            raise ConfigError(f"`{key}[{idx}]` must be numeric. Received: {item}")
        if strictly_positive and item <= 0:
            raise ConfigError(f"`{key}[{idx}]` must be > 0. Received: {item}")


def _ensure_positive_float(value: Any, key: str) -> None:
    if not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"`{key}` must be a positive number. Received: {value}")


def validate_config(config: Mapping[str, Any]) -> None:
    """Validate key configuration fields and value ranges."""
    required_sections = [
        "dataset",
        "output",
        "model",
        "runtime",
        "train",
        "optimizer",
        "scheduler",
        "augmentation",
        "evaluation",
        "inference",
        "logging",
        "checkpoint",
    ]
    for section in required_sections:
        if section not in config:
            raise ConfigError(f"Missing required section: `{section}`")

    model_cfg = config["model"]
    backbone = model_cfg.get("backbone")
    if backbone not in SUPPORTED_BACKBONES:
        raise ConfigError(
            f"Unsupported backbone `{backbone}`. Supported: {sorted(SUPPORTED_BACKBONES)}"
        )

    num_classes = model_cfg.get("num_classes")
    if num_classes is not None:
        _ensure_positive_int(num_classes, "model.num_classes")

    runtime_cfg = config["runtime"]
    if runtime_cfg.get("device") not in SUPPORTED_DEVICES:
        raise ConfigError(
            f"Unsupported runtime.device `{runtime_cfg.get('device')}`. "
            f"Supported: {sorted(SUPPORTED_DEVICES)}"
        )
    _ensure_positive_int(runtime_cfg.get("seed"), "runtime.seed")

    dataset_cfg = config["dataset"]
    _ensure_positive_int(dataset_cfg.get("input_size"), "dataset.input_size")
    normalization_cfg = dataset_cfg.get("normalization", {})
    normalization_method = str(normalization_cfg.get("method", "imagenet")).lower()
    if normalization_method not in SUPPORTED_NORMALIZATION_METHODS:
        raise ConfigError(
            f"Unsupported dataset.normalization.method `{normalization_method}`. "
            f"Supported: {sorted(SUPPORTED_NORMALIZATION_METHODS)}"
        )
    if normalization_method == "custom":
        _ensure_float_triplet(normalization_cfg.get("mean"), "dataset.normalization.mean")
        _ensure_float_triplet(
            normalization_cfg.get("std"),
            "dataset.normalization.std",
            strictly_positive=True,
        )
    if normalization_method in {"minmax", "minmax_0_1", "minmax_neg1_pos1", "minmax_-1_1"}:
        _ensure_positive_float(normalization_cfg.get("eps", 1e-6), "dataset.normalization.eps")

    train_cfg = config["train"]
    _ensure_positive_int(train_cfg.get("epochs"), "train.epochs")
    _ensure_positive_int(train_cfg.get("batch_size"), "train.batch_size")
    _ensure_positive_int(train_cfg.get("num_workers"), "train.num_workers")
    _ensure_positive_int(train_cfg.get("log_interval"), "train.log_interval")

    clip_cfg = train_cfg.get("gradient_clipping", {})
    if clip_cfg.get("enabled", False):
        _ensure_non_negative_float(clip_cfg.get("max_norm"), "train.gradient_clipping.max_norm")

    early_stopping_cfg = train_cfg.get("early_stopping", {})
    if early_stopping_cfg.get("enabled", False):
        _ensure_positive_int(early_stopping_cfg.get("patience"), "train.early_stopping.patience")
        _ensure_non_negative_float(early_stopping_cfg.get("min_delta"), "train.early_stopping.min_delta")
        if early_stopping_cfg.get("mode") not in {"min", "max"}:
            raise ConfigError("`train.early_stopping.mode` must be either `min` or `max`.")

    optimizer_cfg = config["optimizer"]
    if optimizer_cfg.get("name") not in SUPPORTED_OPTIMIZERS:
        raise ConfigError(
            f"Unsupported optimizer `{optimizer_cfg.get('name')}`. "
            f"Supported: {sorted(SUPPORTED_OPTIMIZERS)}"
        )
    _ensure_non_negative_float(optimizer_cfg.get("lr"), "optimizer.lr")
    _ensure_non_negative_float(optimizer_cfg.get("weight_decay"), "optimizer.weight_decay")

    scheduler_cfg = config["scheduler"]
    if scheduler_cfg.get("name") not in SUPPORTED_SCHEDULERS:
        raise ConfigError(
            f"Unsupported scheduler `{scheduler_cfg.get('name')}`. "
            f"Supported: {sorted(SUPPORTED_SCHEDULERS)}"
        )

    augmentation_cfg = config["augmentation"]
    if not isinstance(augmentation_cfg.get("enabled", True), bool):
        raise ConfigError("`augmentation.enabled` must be a boolean (`true` or `false`).")

    eval_aug_cfg = augmentation_cfg.get("eval", {})
    resize_value = eval_aug_cfg.get("resize")
    if resize_value is not None:
        _ensure_positive_int(resize_value, "augmentation.eval.resize")

    center_crop_value = eval_aug_cfg.get("center_crop")
    if center_crop_value is not None:
        _ensure_positive_int(center_crop_value, "augmentation.eval.center_crop")

    top_k = config["evaluation"].get("top_k", [1])
    if not isinstance(top_k, list) or not top_k:
        raise ConfigError("`evaluation.top_k` must be a non-empty list of integers.")
    for idx, k in enumerate(top_k):
        _ensure_positive_int(k, f"evaluation.top_k[{idx}]")

    inference_top_k = config["inference"].get("top_k", 1)
    _ensure_positive_int(inference_top_k, "inference.top_k")

    ckpt_cfg = config["checkpoint"]
    _ensure_non_negative_int(ckpt_cfg.get("save_frequency"), "checkpoint.save_frequency")
    if ckpt_cfg.get("mode") not in {"min", "max"}:
        raise ConfigError("`checkpoint.mode` must be either `min` or `max`.")


def load_config(config_path: str | Path, overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Load, merge defaults, apply overrides and validate configuration."""
    config_file = Path(config_path)
    if not config_file.exists():
        raise ConfigError(f"Config file not found: {config_file}")

    try:
        # Use utf-8-sig to transparently handle JSON files saved with UTF-8 BOM.
        user_config = json.loads(config_file.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in config file `{config_file}`: {exc}") from exc

    config = copy.deepcopy(DEFAULT_CONFIG)
    deep_update(config, user_config)

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                set_by_dotted_key(config, key, value)

    config_anchor = config_file.parent
    config["dataset"]["root"] = _resolve_path(config["dataset"]["root"], config_anchor)
    config["output"]["root"] = _resolve_path(config["output"]["root"], config_anchor)

    validate_config(config)
    return config


def save_config(config: Mapping[str, Any], output_path: str | Path) -> None:
    """Persist resolved configuration to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
