# Custom Augmentations

Augmentations are defined in `src/data/transforms.py` and configured under `augmentation`.

Set `augmentation.enabled` to `false` to disable all training-time random augmentations globally.
Input image size is controlled from `dataset.input_size`.
Normalization method is controlled from `dataset.normalization`.
Min-max options are available with `dataset.normalization.method = minmax` or `minmax_neg1_pos1`.

## Current Train Augmentations

- random resized crop
- horizontal flip
- vertical flip
- random rotation
- color jitter
- tensor conversion + normalization

## Current Eval Augmentations

- resize
- center crop
- tensor conversion + normalization

## How to Add New Augmentations

1. Open `src/data/transforms.py`.
2. Add config-driven logic in `build_train_transform` or `build_eval_transform`.
3. Add defaults in `src/utils/config.py` (`DEFAULT_CONFIG`).
4. Add validation checks in `validate_config` if needed.
5. Document the new options in `configs/config.json` and README/docs.

## Example Pattern

```python
blur_cfg = train_cfg.get("gaussian_blur", {})
if blur_cfg.get("enabled", False):
    ops.append(transforms.GaussianBlur(kernel_size=blur_cfg.get("kernel_size", 3)))
```

Then add this section to config:

```json
"gaussian_blur": {
  "enabled": true,
  "kernel_size": 3
}
```
