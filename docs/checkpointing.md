# Checkpointing

Checkpoint logic is implemented in:

- `src/training/checkpoint.py`
- `src/training/trainer.py`

## Files Saved

- `latest_checkpoint.pth`: overwritten every epoch
- `checkpoint_epoch_XXX.pth`: periodic snapshots by `checkpoint.save_frequency`
- `best_model.pth`: best validation model based on monitored metric

## What a Checkpoint Contains

- model state dict
- optimizer state dict
- scheduler state dict (if used)
- AMP scaler state dict (if AMP enabled)
- epoch number
- best score
- config snapshot
- class-to-index mapping
- last validation metrics

## Selecting Best Model

Configured with:

- `checkpoint.monitor` (for example `accuracy`, `f1`, `loss`)
- `checkpoint.mode` (`max` or `min`)

`best_model.pth` is updated only when the monitored metric improves.

## Resume Training

Set `train.resume_from` in config or pass `--resume` to `train.py`.

Resume restores:

- model weights
- optimizer/scheduler states
- scaler state
- starting epoch
- best score tracking

## Recommendation

Use `best_model.pth` for test/inference and `latest_checkpoint.pth` for continuing interrupted training.
