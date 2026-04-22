"""Inference utilities for single images and folders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping

import torch
from PIL import Image
from torch.amp import autocast

from src.data.transforms import build_eval_transform
from src.models import create_model
from src.training.checkpoint import load_checkpoint


class Predictor:
    """Load trained model and perform predictions."""

    def __init__(
        self,
        config: Mapping[str, Any],
        checkpoint_path: str | Path,
        device: torch.device,
    ) -> None:
        self.config = config
        self.device = device
        self.checkpoint_path = str(Path(checkpoint_path).resolve())
        self.checkpoint = load_checkpoint(checkpoint_path, map_location=device)

        if "class_to_idx" not in self.checkpoint:
            raise KeyError("Checkpoint is missing `class_to_idx`, required for inference labels.")

        self.class_to_idx = self.checkpoint["class_to_idx"]
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        self.num_classes = len(self.class_to_idx)
        backbone = config["model"]["backbone"]

        self.model = create_model(
            backbone=backbone,
            num_classes=self.num_classes,
            pretrained=False,
        )
        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = build_eval_transform(
            dataset_cfg=config["dataset"],
            augmentation_cfg=config["augmentation"],
            input_size=int(config["dataset"]["input_size"]),
        )
        self.top_k = min(int(config["inference"].get("top_k", 5)), self.num_classes)
        self.use_amp = bool(config["train"].get("mixed_precision", False)) and self.device.type == "cuda"
        self.valid_extensions = tuple(ext.lower() for ext in config["dataset"]["image_extensions"])

    def _predict_batch(self, batch_tensors: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            with autocast(device_type="cuda", enabled=self.use_amp):
                logits = self.model(batch_tensors)
                probs = torch.softmax(logits, dim=1)
        return probs

    def _format_prediction(self, image_path: str, probs: torch.Tensor) -> Dict[str, Any]:
        confidences, indices = torch.topk(probs, k=self.top_k, dim=0)
        topk = []
        for conf, idx in zip(confidences.tolist(), indices.tolist()):
            topk.append({"class": self.idx_to_class[int(idx)], "confidence": float(conf)})

        return {
            "image_path": image_path,
            "predicted_class": topk[0]["class"],
            "confidence": topk[0]["confidence"],
            "top_k": topk,
        }

    def predict_pil_image(self, image: Image.Image, image_id: str = "in_memory_image") -> Dict[str, Any]:
        """Predict class probabilities for an in-memory PIL image."""
        rgb_image = image.convert("RGB")
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)
        probs = self._predict_batch(tensor)[0].detach().cpu()
        return self._format_prediction(image_id, probs)

    def predict_image(self, image_path: str | Path) -> Dict[str, Any]:
        """Predict class probabilities for a single image."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Input image not found: {path}")

        with Image.open(path) as image:
            return self.predict_pil_image(image=image, image_id=str(path))

    def predict_folder(self, folder_path: str | Path, batch_size: int | None = None) -> List[Dict[str, Any]]:
        """Predict all images in a folder recursively."""
        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"Input folder not found: {folder}")

        paths = [
            p
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix.lower() in self.valid_extensions
        ]
        if not paths:
            raise ValueError(f"No images found under: {folder}")

        bs = batch_size or int(self.config["inference"].get("batch_size", 32))
        predictions: List[Dict[str, Any]] = []

        for start in range(0, len(paths), bs):
            batch_paths = paths[start : start + bs]
            tensors = []
            for path in batch_paths:
                with Image.open(path) as image:
                    image = image.convert("RGB")
                    tensors.append(self.transform(image))
            batch_tensor = torch.stack(tensors, dim=0).to(self.device)

            probs = self._predict_batch(batch_tensor).detach().cpu()
            for path, prob in zip(batch_paths, probs):
                predictions.append(self._format_prediction(str(path), prob))

        return predictions
