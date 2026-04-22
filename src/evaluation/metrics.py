"""Metric computation utilities for classification."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def _compute_topk_accuracy(probabilities: np.ndarray, targets: np.ndarray, k: int) -> float:
    if probabilities.size == 0:
        return 0.0
    k = max(1, min(k, probabilities.shape[1]))
    topk_indices = np.argpartition(probabilities, -k, axis=1)[:, -k:]
    matches = np.any(topk_indices == targets[:, None], axis=1)
    return float(matches.mean())


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probabilities: np.ndarray,
    metric_cfg: Mapping[str, Any],
    labels: Iterable[int],
) -> Dict[str, Any]:
    """Compute primary classification metrics for binary and multiclass tasks."""
    y_true_np = np.asarray(y_true, dtype=np.int64)
    y_pred_np = np.asarray(y_pred, dtype=np.int64)

    average = str(metric_cfg.get("average", "macro"))
    zero_division = int(metric_cfg.get("zero_division", 0))

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true_np, y_pred_np)),
        "precision": float(
            precision_score(
                y_true_np,
                y_pred_np,
                average=average,
                zero_division=zero_division,
            )
        ),
        "recall": float(
            recall_score(
                y_true_np,
                y_pred_np,
                average=average,
                zero_division=zero_division,
            )
        ),
        "f1": float(
            f1_score(
                y_true_np,
                y_pred_np,
                average=average,
                zero_division=zero_division,
            )
        ),
    }

    for k in metric_cfg.get("top_k", [1]):
        metrics[f"top{k}_accuracy"] = _compute_topk_accuracy(probabilities, y_true_np, int(k))

    label_list = list(labels)
    cm = confusion_matrix(y_true_np, y_pred_np, labels=label_list)
    metrics["classification_report"] = classification_report(
        y_true_np,
        y_pred_np,
        labels=label_list,
        output_dict=True,
        zero_division=zero_division,
    )
    return {"metrics": metrics, "confusion_matrix": cm}
