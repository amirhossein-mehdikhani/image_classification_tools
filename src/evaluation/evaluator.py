"""Evaluation routines and artifact export helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import compute_classification_metrics
from src.utils.files import ensure_dir, save_json, save_rows_to_csv


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    metric_cfg: Mapping[str, Any],
    use_amp: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run model evaluation and compute configured metrics."""
    model.eval()
    running_loss = 0.0
    total_samples = 0

    all_targets = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        progress = tqdm(dataloader, desc="Evaluate", leave=False)
        for images, targets, _ in progress:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

            all_targets.extend(targets.cpu().numpy().tolist())
            all_predictions.extend(preds.cpu().numpy().tolist())
            all_probabilities.append(probs.cpu().numpy())

    if total_samples == 0:
        raise ValueError("No samples were found in dataloader during evaluation.")

    probabilities_np = np.concatenate(all_probabilities, axis=0)
    labels = list(range(probabilities_np.shape[1]))

    metrics_payload = compute_classification_metrics(
        y_true=all_targets,
        y_pred=all_predictions,
        probabilities=probabilities_np,
        metric_cfg=metric_cfg,
        labels=labels,
    )

    metrics = metrics_payload["metrics"]
    metrics["loss"] = running_loss / total_samples

    details = {
        "confusion_matrix": metrics_payload["confusion_matrix"],
        "y_true": all_targets,
        "y_pred": all_predictions,
    }

    return metrics, details


def _save_confusion_matrix_csv(
    confusion_matrix_data: np.ndarray,
    class_names: Sequence[str],
    output_path: Path,
) -> None:
    rows = []
    for row_idx, class_name in enumerate(class_names):
        row_dict = {"class": class_name}
        for col_idx, pred_name in enumerate(class_names):
            row_dict[pred_name] = int(confusion_matrix_data[row_idx, col_idx])
        rows.append(row_dict)
    save_rows_to_csv(rows, output_path)


def _save_confusion_matrix_plot(
    confusion_matrix_data: np.ndarray,
    class_names: Sequence[str],
    output_path: Path,
) -> None:
    figure_size = max(6, min(16, len(class_names) * 0.7))
    plt.figure(figsize=(figure_size, figure_size))
    plt.imshow(confusion_matrix_data, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    threshold = confusion_matrix_data.max() / 2.0 if confusion_matrix_data.size > 0 else 0.0
    for i in range(confusion_matrix_data.shape[0]):
        for j in range(confusion_matrix_data.shape[1]):
            plt.text(
                j,
                i,
                int(confusion_matrix_data[i, j]),
                ha="center",
                va="center",
                color="white" if confusion_matrix_data[i, j] > threshold else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_evaluation_outputs(
    metrics: Mapping[str, Any],
    confusion_matrix_data: np.ndarray,
    class_names: Sequence[str],
    output_dir: str | Path,
    prefix: str,
    save_plot: bool = True,
) -> None:
    """Save evaluation metrics and confusion matrix artifacts."""
    output_path = ensure_dir(output_dir)

    serializable_metrics = dict(metrics)
    report = serializable_metrics.get("classification_report")
    if report is not None:
        serializable_metrics["classification_report"] = report

    save_json(serializable_metrics, output_path / f"{prefix}_metrics.json")

    _save_confusion_matrix_csv(
        confusion_matrix_data=np.asarray(confusion_matrix_data),
        class_names=class_names,
        output_path=output_path / f"{prefix}_confusion_matrix.csv",
    )

    if save_plot:
        _save_confusion_matrix_plot(
            confusion_matrix_data=np.asarray(confusion_matrix_data),
            class_names=class_names,
            output_path=output_path / f"{prefix}_confusion_matrix.png",
        )
