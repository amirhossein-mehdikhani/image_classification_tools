# Project Structure

```text
image_classification_tools/
  configs/
    config.json
  docs/
    add_backbone.md
    checkpointing.md
    configuration_guide.md
    custom_augmentations.md
    metrics.md
    project_structure.md
  outputs/
  src/
    data/
      dataloaders.py
      datasets.py
      transforms.py
    models/
      backbone_factory.py
    training/
      checkpoint.py
      losses.py
      optimizers.py
      schedulers.py
      trainer.py
    evaluation/
      evaluator.py
      metrics.py
    inference/
      predictor.py
    utils/
      config.py
      device.py
      files.py
      logger.py
      seed.py
  train.py
  test.py
  infer.py
  requirements.txt
  README.md
```

## Responsibilities

- `src/data`: dataset parsing, class mapping, transforms, dataloaders
- `src/models`: model backbone factory and classifier head replacement
- `src/training`: training loop, losses, optimizer/scheduler, checkpoint manager
- `src/evaluation`: metric computation, evaluator, confusion matrix export
- `src/inference`: prediction utilities for image and folder inputs
- `src/utils`: configuration, logging, filesystem, device, reproducibility
- Entry scripts (`train.py`, `test.py`, `infer.py`): user-facing CLI commands

## Design Notes

- Shared logic is kept in `src/` modules for reusability.
- Entry scripts remain thin wrappers around reusable components.
- The architecture is intentionally open for extension (new backbones, losses, schedulers, metrics).
