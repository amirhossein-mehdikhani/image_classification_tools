# Configuration Guide

The framework is configured via `configs/config.json`.

## Sections

## `dataset`

- `root`: dataset root directory (contains `train/`, `val/`, `test/`)
- `train_split`, `val_split`, `test_split`: split folder names
- `input_size`: target input image size for train/val/test/inference transforms
- `normalization`: image normalization settings
  - `method`: `imagenet`, `custom`, `none`, `zero_center`, `minmax`, `minmax_0_1`, `minmax_neg1_pos1`, `minmax_-1_1`
  - `mean`, `std`: used when `method` is `custom` (3-channel lists)
  - `eps`: small positive value for min-max denominator stability
- `image_extensions`: accepted image extensions

## `output`

- `root`: base directory for artifacts
- `experiment_name`: identifier used in output folder names
- `timestamped`: include timestamp in run directory name

## `model`

- `backbone`: model architecture name
- `num_classes`: integer or `null` (auto-detect from train folders)
- `pretrained`: whether to load torchvision pretrained weights

## `runtime`

- `device`: `auto`, `cpu`, `cuda`, `mps`
- `seed`: random seed
- `deterministic`: deterministic CuDNN settings

## `train`

- `epochs`, `batch_size`, `num_workers`, `pin_memory`
- `mixed_precision`: enables AMP on CUDA
- `resume_from`: checkpoint path for resume
- `log_interval`: batch logging interval
- `loss`: currently supports `cross_entropy` and `label_smoothing`
- `gradient_clipping`: enable and configure max norm
- `early_stopping`: patience/min_delta/monitor/mode

## `optimizer`

Supported values for `name`:

- `sgd`
- `adam`
- `adamw`
- `rmsprop`

Core fields: `lr`, `weight_decay` (+ optimizer-specific fields).

## `scheduler`

Supported values for `name`:

- `none`
- `step`
- `multistep`
- `cosine`
- `reduce_on_plateau`
- `onecycle`

Provide the required parameters for the chosen scheduler.

## `augmentation`

- `enabled`: global training-augmentation switch (`true`/`false`)
- `train`: random crop, flips, rotation, color jitter
- `eval`: resize + center crop (`null` means auto from `dataset.input_size`)

## `evaluation`

- `top_k`: list of top-k metrics (for example `[1, 5]`)
- `average`: averaging strategy for precision/recall/F1
- `zero_division`: sklearn zero-division handling
- `save_confusion_matrix`: save matrix image and CSV

## `inference`

- `top_k`: number of predictions to return
- `batch_size`: folder inference batch size

## `logging`

- `level`: standard logging levels (`INFO`, `DEBUG`, ...)
- `save_to_file`: writes stage log files

## `checkpoint`

- `save_frequency`: periodic checkpoint interval
- `save_best`: whether to save best model
- `monitor`: validation metric key
- `mode`: `min` or `max`

## CLI Overrides

You can override key config values from CLI. Example:

```bash
python train.py --config configs/config.json --backbone vit_b_16 --epochs 60 --lr 1e-4
```

Overrides are merged on top of the file config at runtime.
