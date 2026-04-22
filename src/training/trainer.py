"""Training engine implementation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping

import torch
from torch.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.evaluation.evaluator import evaluate_model, save_evaluation_outputs
from src.training.checkpoint import CheckpointManager, load_checkpoint
from src.training.schedulers import SchedulerBundle
from src.utils.files import save_json, save_rows_to_csv


class Trainer:
    """Train/validate image classification models with production features."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler_bundle: SchedulerBundle,
        device: torch.device,
        config: Mapping[str, Any],
        class_to_idx: Mapping[str, int],
        output_dir: str | Path,
        logger: logging.Logger,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler_bundle = scheduler_bundle
        self.device = device
        self.config = config
        self.class_to_idx = dict(class_to_idx)
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        self.output_dir = Path(output_dir)
        self.logger = logger

        train_cfg = config["train"]
        checkpoint_cfg = config["checkpoint"]

        self.epochs = int(train_cfg["epochs"])
        self.log_interval = int(train_cfg.get("log_interval", 20))

        clip_cfg = train_cfg.get("gradient_clipping", {})
        self.use_grad_clip = bool(clip_cfg.get("enabled", False))
        self.max_grad_norm = float(clip_cfg.get("max_norm", 1.0))

        self.early_cfg = train_cfg.get("early_stopping", {})
        self.early_enabled = bool(self.early_cfg.get("enabled", False))
        self.early_patience = int(self.early_cfg.get("patience", 8))
        self.early_min_delta = float(self.early_cfg.get("min_delta", 0.0))
        self.early_monitor = str(self.early_cfg.get("monitor", checkpoint_cfg.get("monitor", "accuracy")))
        self.early_mode = str(self.early_cfg.get("mode", checkpoint_cfg.get("mode", "max")))

        self.monitor_metric = str(checkpoint_cfg.get("monitor", "accuracy"))
        self.monitor_mode = str(checkpoint_cfg.get("mode", "max"))

        self.use_amp = bool(train_cfg.get("mixed_precision", False)) and self.device.type == "cuda"
        self.scaler = GradScaler(device="cuda", enabled=self.use_amp)

        self.checkpoint_manager = CheckpointManager(
            output_dir=self.output_dir,
            save_frequency=int(checkpoint_cfg.get("save_frequency", 1)),
            save_best=bool(checkpoint_cfg.get("save_best", True)),
            monitor=self.monitor_metric,
            mode=self.monitor_mode,
            logger=self.logger,
        )

        self.start_epoch = 1
        self.history: List[Dict[str, Any]] = []

    def _early_stopping_improved(self, current: float, best: float) -> bool:
        if self.early_mode == "max":
            return current > (best + self.early_min_delta)
        return current < (best - self.early_min_delta)

    def _resume_if_requested(self) -> None:
        resume_path = str(self.config["train"].get("resume_from", "")).strip()
        if not resume_path:
            return

        checkpoint = load_checkpoint(resume_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])

        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if (
            self.scheduler_bundle.scheduler is not None
            and "scheduler_state_dict" in checkpoint
            and checkpoint["scheduler_state_dict"] is not None
        ):
            self.scheduler_bundle.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if self.use_amp and checkpoint.get("scaler_state_dict"):
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        self.start_epoch = int(checkpoint.get("epoch", 0)) + 1
        self.checkpoint_manager.best_score = float(checkpoint.get("best_score", self.checkpoint_manager.best_score))
        self.logger.info("Resumed training from checkpoint: %s (epoch=%s)", resume_path, checkpoint.get("epoch"))

    def _train_one_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        running_loss = 0.0
        running_correct = 0
        total_samples = 0

        progress = tqdm(self.train_loader, desc=f"Train {epoch}/{self.epochs}", leave=False)
        for step, batch in enumerate(progress, start=1):
            images, targets, _ = batch
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            self.scaler.scale(loss).backward()

            if self.use_grad_clip:
                self.scaler.unscale_(self.optimizer)
                clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scheduler_bundle.scheduler is not None and self.scheduler_bundle.step_per_batch:
                self.scheduler_bundle.scheduler.step()

            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            predictions = logits.argmax(dim=1)
            running_correct += (predictions == targets).sum().item()
            total_samples += batch_size

            avg_loss = running_loss / max(1, total_samples)
            avg_acc = running_correct / max(1, total_samples)
            progress.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.4f}")

            if step % self.log_interval == 0:
                self.logger.info(
                    "Epoch %d | Step %d/%d | loss=%.4f | acc=%.4f",
                    epoch,
                    step,
                    len(self.train_loader),
                    avg_loss,
                    avg_acc,
                )

        epoch_loss = running_loss / max(1, total_samples)
        epoch_acc = running_correct / max(1, total_samples)
        return {"loss": epoch_loss, "accuracy": epoch_acc}

    def train(self) -> Dict[str, Any]:
        """Execute full train/validate loop."""
        self._resume_if_requested()

        early_best = float("-inf") if self.early_mode == "max" else float("inf")
        early_counter = 0

        for epoch in range(self.start_epoch, self.epochs + 1):
            train_metrics = self._train_one_epoch(epoch)
            val_metrics, val_details = evaluate_model(
                model=self.model,
                dataloader=self.val_loader,
                criterion=self.criterion,
                device=self.device,
                metric_cfg=self.config["evaluation"],
                use_amp=self.use_amp,
            )

            monitor_value = val_metrics.get(self.monitor_metric)
            if monitor_value is None:
                available_keys = sorted(val_metrics.keys())
                raise KeyError(
                    f"Monitor metric `{self.monitor_metric}` is missing in validation metrics. "
                    f"Available metrics: {available_keys}"
                )

            if self.scheduler_bundle.scheduler is not None and not self.scheduler_bundle.step_per_batch:
                if self.scheduler_bundle.requires_metric:
                    self.scheduler_bundle.scheduler.step(monitor_value)
                else:
                    self.scheduler_bundle.scheduler.step()

            current_lr = float(self.optimizer.param_groups[0]["lr"])
            history_item = {
                "epoch": epoch,
                "lr": current_lr,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items() if k != "confusion_matrix"},
            }
            self.history.append(history_item)

            self.logger.info(
                "Epoch %d summary | train_loss=%.4f train_acc=%.4f | "
                "val_loss=%.4f val_acc=%.4f val_f1=%.4f | lr=%.6f",
                epoch,
                train_metrics.get("loss", 0.0),
                train_metrics.get("accuracy", 0.0),
                val_metrics.get("loss", 0.0),
                val_metrics.get("accuracy", 0.0),
                val_metrics.get("f1", 0.0),
                current_lr,
            )

            state = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": (
                    self.scheduler_bundle.scheduler.state_dict()
                    if self.scheduler_bundle.scheduler is not None
                    else None
                ),
                "scaler_state_dict": self.scaler.state_dict() if self.use_amp else None,
                "class_to_idx": self.class_to_idx,
                "config": self.config,
                "val_metrics": val_metrics,
            }
            self.checkpoint_manager.save(epoch=epoch, checkpoint_state=state, monitor_score=float(monitor_value))

            if epoch == self.epochs:
                save_evaluation_outputs(
                    metrics=val_metrics,
                    confusion_matrix_data=val_details["confusion_matrix"],
                    class_names=list(self.class_to_idx.keys()),
                    output_dir=self.output_dir / "validation_outputs",
                    prefix=f"val_epoch_{epoch:03d}",
                    save_plot=self.config["evaluation"].get("save_confusion_matrix", True),
                )

            if self.early_enabled:
                early_metric_value = val_metrics.get(self.early_monitor)
                if early_metric_value is None:
                    raise KeyError(
                        f"Early stopping monitor metric `{self.early_monitor}` not found in val metrics."
                    )

                if self._early_stopping_improved(float(early_metric_value), early_best):
                    early_best = float(early_metric_value)
                    early_counter = 0
                else:
                    early_counter += 1
                    self.logger.info(
                        "Early stopping counter: %d/%d",
                        early_counter,
                        self.early_patience,
                    )
                    if early_counter >= self.early_patience:
                        self.logger.info("Early stopping triggered at epoch %d", epoch)
                        break

        history_json_path = self.output_dir / "training_history.json"
        history_csv_path = self.output_dir / "training_history.csv"
        save_json({"history": self.history}, history_json_path)
        save_rows_to_csv(self.history, history_csv_path)

        return {
            "history": self.history,
            "latest_checkpoint": str(self.checkpoint_manager.latest_path),
            "best_checkpoint": str(self.checkpoint_manager.best_path),
            "output_dir": str(self.output_dir),
        }
