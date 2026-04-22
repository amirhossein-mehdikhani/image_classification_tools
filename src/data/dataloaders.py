"""Dataloader builders for train/validation/test splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping

from torch.utils.data import DataLoader

from .datasets import FolderClassificationDataset, discover_classes
from .transforms import build_eval_transform, build_train_transform


def _split_path(dataset_cfg: Mapping[str, Any], split_key: str) -> Path:
    root = Path(dataset_cfg["root"])
    split_name = dataset_cfg[split_key]
    return root / split_name


def build_class_mapping(config: Mapping[str, Any]) -> Dict[str, int]:
    """Discover classes from training split and validate num_classes if provided."""
    dataset_cfg = config["dataset"]
    class_to_idx = discover_classes(_split_path(dataset_cfg, "train_split"))

    configured_num_classes = config["model"].get("num_classes")
    if configured_num_classes is not None and configured_num_classes != len(class_to_idx):
        raise ValueError(
            "Configured model.num_classes does not match number of discovered train classes. "
            f"Configured={configured_num_classes}, discovered={len(class_to_idx)}"
        )

    return class_to_idx


def build_dataloaders(
    config: Mapping[str, Any],
    class_to_idx: Mapping[str, int],
    include_train: bool = True,
    include_val: bool = True,
    include_test: bool = True,
) -> MutableMapping[str, DataLoader]:
    """Build split dataloaders from configuration."""
    dataset_cfg = config["dataset"]
    train_cfg = config["train"]

    input_size = int(dataset_cfg["input_size"])
    train_transform = build_train_transform(
        dataset_cfg=dataset_cfg,
        augmentation_cfg=config["augmentation"],
        input_size=input_size,
    )
    eval_transform = build_eval_transform(
        dataset_cfg=dataset_cfg,
        augmentation_cfg=config["augmentation"],
        input_size=input_size,
    )

    loaders: MutableMapping[str, DataLoader] = {}
    common_loader_args = {
        "batch_size": train_cfg["batch_size"],
        "num_workers": train_cfg["num_workers"],
        "pin_memory": bool(train_cfg.get("pin_memory", True)),
    }

    extensions = dataset_cfg["image_extensions"]

    if include_train:
        train_dataset = FolderClassificationDataset(
            root=_split_path(dataset_cfg, "train_split"),
            class_to_idx=class_to_idx,
            image_extensions=extensions,
            transform=train_transform,
        )
        loaders["train"] = DataLoader(
            train_dataset,
            shuffle=True,
            drop_last=False,
            **common_loader_args,
        )

    if include_val:
        val_dataset = FolderClassificationDataset(
            root=_split_path(dataset_cfg, "val_split"),
            class_to_idx=class_to_idx,
            image_extensions=extensions,
            transform=eval_transform,
        )
        loaders["val"] = DataLoader(
            val_dataset,
            shuffle=False,
            drop_last=False,
            **common_loader_args,
        )

    if include_test:
        test_dataset = FolderClassificationDataset(
            root=_split_path(dataset_cfg, "test_split"),
            class_to_idx=class_to_idx,
            image_extensions=extensions,
            transform=eval_transform,
        )
        loaders["test"] = DataLoader(
            test_dataset,
            shuffle=False,
            drop_last=False,
            **common_loader_args,
        )

    return loaders
