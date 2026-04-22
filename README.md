# Image Classification Tools (PyTorch)

A production-grade, modular image classification framework built with PyTorch and torchvision.

This project is designed as an extensible deep learning codebase rather than a single-script example. It provides a configurable pipeline for training, validation, testing, and inference with robust checkpointing, logging, and metric reporting.

## Features

- Modular architecture (`src/data`, `src/models`, `src/training`, `src/evaluation`, `src/inference`, `src/utils`)
- Full pipeline support:
  - training
  - validation
  - testing
  - single-image and folder-based inference
- JSON-driven configuration (`configs/config.json`)
- Supported backbones (config-selectable):
  - `resnet18`, `resnet34`, `resnet50`, `resnet101`
  - `efficientnet_b0`, `efficientnet_b3`
  - `mobilenet_v3_large`
  - `densenet121`
  - `vit_b_16`
  - `convnext_tiny`
- Optional pretrained weights
- Configurable augmentation, optimizer, scheduler, and loss
- Mixed precision support
- Gradient clipping and early stopping
- Checkpoint management (latest, periodic, best)
- Evaluation metrics:
  - accuracy
  - top-k accuracy
  - precision
  - recall
  - F1-score
  - confusion matrix
- Structured output artifacts (logs, configs, metrics, matrices, predictions)

## Dataset Format

The dataset folder must follow this structure exactly:

```text
input_root/
  train/
    class1/
      image1.png
      image2.png
    class2/
      ...
  val/
    ...
  test/
    ...
```

- Class labels are derived from folder names.
- Class-to-index mapping is automatically discovered from `train/`.

## Installation

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Configure the project

Edit `configs/config.json`:

- `dataset.root`: root dataset folder
- `dataset.input_size`: input image size used across train/val/test/inference
- `dataset.normalization.method`: `imagenet`, `custom`, `none`, `zero_center`, `minmax`, `minmax_0_1`, `minmax_neg1_pos1`, or `minmax_-1_1`
- `model.backbone`: one of the supported backbones
- `output.root` and `output.experiment_name`
- `augmentation.enabled`: set `false` to disable training-time augmentations
- `augmentation.eval.resize` / `augmentation.eval.center_crop`: set to `null` to auto-follow `dataset.input_size`
- training, optimizer, scheduler, augmentation, evaluation settings

### 2. Train

```bash
python train.py --config configs/config.json
```

Optional overrides:

```bash
python train.py --config configs/config.json --backbone vit_b_16 --epochs 50 --lr 1e-4 --device cuda
```

### 3. Test

```bash
python test.py --config configs/config.json --checkpoint outputs/<run_dir>/best_model.pth
```

### 4. Inference

Single image:

```bash
python infer.py --config configs/config.json --checkpoint outputs/<run_dir>/best_model.pth --input path/to/image.png
```

Folder inference:

```bash
python infer.py --config configs/config.json --checkpoint outputs/<run_dir>/best_model.pth --input path/to/folder
```

### 5. Programmatic usage (without CLI)

```python
from src import load_inference_predictor, run_inference, run_test, run_training

# Train
train_result = run_training(
    config_path="configs/config.json",
    overrides={
        "train.epochs": 10,
        "runtime.device": "cuda",
    },
)

# Test
test_result = run_test(
    checkpoint_path=train_result["best_checkpoint"],
    config_path="configs/config.json",
)

# Inference
infer_result = run_inference(
    input_path="path/to/image_or_folder",
    checkpoint_path=train_result["best_checkpoint"],
    config_path="configs/config.json",
    overrides={"inference.top_k": 3},
)

# In-memory image inference (without saving image file)
from PIL import Image
loaded_image = Image.open("path/to/image.png")
infer_mem_result = run_inference(
    input_path=None,
    input_image=loaded_image,
    image_id="request_42_image",
    checkpoint_path=train_result["best_checkpoint"],
    config_path="configs/config.json",
)

# Reuse loaded model for many inference calls (no repeated model loading)
predictor = load_inference_predictor(
    checkpoint_path=train_result["best_checkpoint"],
    config_path="configs/config.json",
)
for idx, image_path in enumerate(["img1.png", "img2.png"]):
    run_inference(
        input_path=image_path,
        predictor=predictor,
        output_dir=f"outputs/infer_batch_{idx}",
    )

# Reuse predictor + in-memory image + disable saving output directory/files
result = run_inference(
    input_path=None,
    input_image=loaded_image,
    image_id="mem_image_1",
    predictor=predictor,
    save_outputs=False,
)
# result["predictions"] contains the prediction payload in memory
```

Available API functions:
- `run_training(config_path="configs/config.json", overrides=None)`
- `run_test(checkpoint_path, config_path="configs/config.json", overrides=None, output_dir=None)`
- `run_inference(input_path, checkpoint_path=None, config_path="configs/config.json", overrides=None, output_dir=None, input_image=None, image_id="in_memory_image", predictor=None, save_outputs=True)`
- `load_inference_predictor(checkpoint_path, config_path="configs/config.json", overrides=None)`

## Output Structure

Each run creates a stage-specific output directory under `output.root`:

```text
outputs/
  <experiment>_train_<timestamp>/
    train.log
    resolved_config.json
    class_mapping.json
    latest_checkpoint.pth
    best_model.pth
    checkpoint_epoch_001.pth
    training_history.json
    training_history.csv
    validation_outputs/
      val_epoch_XXX_metrics.json
      val_epoch_XXX_confusion_matrix.csv
      val_epoch_XXX_confusion_matrix.png

  <experiment>_test_<timestamp>/
    test.log
    test_metrics.json
    test_confusion_matrix.csv
    test_confusion_matrix.png
    test_summary.json

  <experiment>_infer_<timestamp>/
    infer.log
    predictions.json
    predictions.csv
    single_prediction.json
```

## Configuration Overview

`configs/config.json` is organized into these sections:

- `dataset`
- `output`
- `model`
- `runtime`
- `train`
- `optimizer`
- `scheduler`
- `augmentation`
- `evaluation`
- `inference`
- `logging`
- `checkpoint`

The loader merges user config with defaults and validates key fields with clear error messages.

## CLI Reference

### train.py

```bash
python train.py \
  --config configs/config.json \
  --dataset-root ../input_root \
  --backbone resnet50 \
  --epochs 30 \
  --batch-size 32 \
  --lr 3e-4 \
  --device auto \
  --resume outputs/<run_dir>/latest_checkpoint.pth
```

### test.py

```bash
python test.py \
  --config configs/config.json \
  --checkpoint outputs/<run_dir>/best_model.pth \
  --batch-size 64 \
  --device cuda
```

### infer.py

```bash
python infer.py \
  --config configs/config.json \
  --checkpoint outputs/<run_dir>/best_model.pth \
  --input path/to/image_or_folder \
  --top-k 5 \
  --device auto
```

## Extending the Framework

See `docs/` for detailed guides:

- `docs/configuration_guide.md`
- `docs/project_structure.md`
- `docs/add_backbone.md`
- `docs/custom_augmentations.md`
- `docs/checkpointing.md`
- `docs/metrics.md`

## Troubleshooting

- `Configured model.num_classes does not match discovered train classes`:
  - Set `model.num_classes` to `null` for automatic detection, or update it to the exact number of train classes.
- `Checkpoint is missing class_to_idx`:
  - Use checkpoints produced by this framework (`best_model.pth` / `latest_checkpoint.pth`).
- `CUDA was requested but no CUDA device is available`:
  - Set `runtime.device` to `auto` or `cpu`.
- Empty split errors (`No images found in dataset split`):
  - Verify the folder structure and image extensions in `dataset.image_extensions`..

## License

Use and modify internally as needed.
