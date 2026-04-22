# Metrics

Metrics are implemented in:

- `src/evaluation/metrics.py`
- `src/evaluation/evaluator.py`

## Computed Metrics

- `loss`
- `accuracy`
- `top{k}_accuracy` for each `k` in `evaluation.top_k`
- `precision`
- `recall`
- `f1`
- `classification_report`
- `confusion_matrix` (saved artifact)

## Binary vs Multiclass

Metrics use sklearn implementations that support both binary and multiclass tasks.

Averaging behavior for precision/recall/F1 is controlled by:

- `evaluation.average` (for example `macro`, `micro`, `weighted`)

Zero-division behavior is controlled by:

- `evaluation.zero_division`

## Top-k Accuracy

For each sample, prediction is considered correct if the true class is among the model's top-k probabilities.

If `k` exceeds number of classes, it is clamped to `num_classes`.

## Saved Evaluation Artifacts

- `<prefix>_metrics.json`
- `<prefix>_confusion_matrix.csv`
- `<prefix>_confusion_matrix.png` (if enabled)

These are produced for validation and test stages.
