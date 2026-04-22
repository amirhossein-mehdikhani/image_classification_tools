"""Programmatic API for train/test/infer workflows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from PIL import Image

from src.data import build_class_mapping, build_dataloaders
from src.evaluation import evaluate_model, save_evaluation_outputs
from src.inference import Predictor
from src.models import create_model
from src.training import Trainer, build_loss, build_optimizer, build_scheduler, load_checkpoint
from src.utils import (
    ensure_dir,
    load_config,
    prepare_stage_output_dir,
    resolve_device,
    save_config,
    save_json,
    save_rows_to_csv,
    set_seed,
    setup_logger,
)


def _predictions_to_csv_rows(predictions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for item in predictions:
        rows.append(
            {
                "image_path": item["image_path"],
                "predicted_class": item["predicted_class"],
                "confidence": item["confidence"],
                "top_k": json.dumps(item["top_k"]),
            }
        )
    return rows


def load_inference_predictor(
    checkpoint_path: str | Path,
    config_path: str | Path = "configs/config.json",
    overrides: Optional[Mapping[str, Any]] = None,
) -> Predictor:
    """Load and return a reusable Predictor instance."""
    config = load_config(config_path, overrides=overrides)
    device = resolve_device(config["runtime"]["device"])
    return Predictor(config=config, checkpoint_path=checkpoint_path, device=device)


def run_training(
    config_path: str | Path = "configs/config.json",
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run training programmatically and return training summary."""
    config = load_config(config_path, overrides=overrides)

    run_dir = prepare_stage_output_dir(config["output"], stage="train")
    log_file = run_dir / "train.log" if config["logging"].get("save_to_file", True) else None
    logger = setup_logger("train", level=config["logging"].get("level", "INFO"), log_file=log_file)

    set_seed(config["runtime"]["seed"], deterministic=config["runtime"].get("deterministic", False))
    device = resolve_device(config["runtime"]["device"])
    logger.info("Using device: %s", device)

    class_to_idx = build_class_mapping(config)
    if config["model"].get("num_classes") is None:
        config["model"]["num_classes"] = len(class_to_idx)

    save_config(config, run_dir / "resolved_config.json")
    save_json(class_to_idx, run_dir / "class_mapping.json")

    dataloaders = build_dataloaders(
        config=config,
        class_to_idx=class_to_idx,
        include_train=True,
        include_val=True,
        include_test=False,
    )

    model = create_model(
        backbone=config["model"]["backbone"],
        num_classes=len(class_to_idx),
        pretrained=bool(config["model"].get("pretrained", True)),
    ).to(device)

    criterion = build_loss(config["train"]["loss"]).to(device)
    optimizer = build_optimizer(model, config["optimizer"])
    scheduler_bundle = build_scheduler(
        optimizer=optimizer,
        scheduler_cfg=config["scheduler"],
        epochs=config["train"]["epochs"],
        steps_per_epoch=len(dataloaders["train"]),
    )

    trainer = Trainer(
        model=model,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        criterion=criterion,
        optimizer=optimizer,
        scheduler_bundle=scheduler_bundle,
        device=device,
        config=config,
        class_to_idx=class_to_idx,
        output_dir=run_dir,
        logger=logger,
    )

    result = trainer.train()
    logger.info("Training completed. Latest checkpoint: %s", result["latest_checkpoint"])
    logger.info("Best checkpoint: %s", result["best_checkpoint"])
    logger.info("Run artifacts: %s", result["output_dir"])
    return result


def run_test(
    checkpoint_path: str | Path,
    config_path: str | Path = "configs/config.json",
    overrides: Optional[Mapping[str, Any]] = None,
    output_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Run test split evaluation programmatically and return summary."""
    config = load_config(config_path, overrides=overrides)

    if output_dir:
        resolved_output_dir = ensure_dir(output_dir)
    else:
        resolved_output_dir = prepare_stage_output_dir(config["output"], stage="test")

    log_file = resolved_output_dir / "test.log" if config["logging"].get("save_to_file", True) else None
    logger = setup_logger("test", level=config["logging"].get("level", "INFO"), log_file=log_file)

    save_config(config, resolved_output_dir / "resolved_config.json")

    device = resolve_device(config["runtime"]["device"])
    logger.info("Using device: %s", device)

    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    class_to_idx = checkpoint.get("class_to_idx") or build_class_mapping(config)
    save_json(class_to_idx, resolved_output_dir / "class_mapping.json")

    model = create_model(
        backbone=config["model"]["backbone"],
        num_classes=len(class_to_idx),
        pretrained=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    dataloaders = build_dataloaders(
        config=config,
        class_to_idx=class_to_idx,
        include_train=False,
        include_val=False,
        include_test=True,
    )

    criterion = build_loss(config["train"]["loss"]).to(device)

    metrics, details = evaluate_model(
        model=model,
        dataloader=dataloaders["test"],
        criterion=criterion,
        device=device,
        metric_cfg=config["evaluation"],
        use_amp=bool(config["train"].get("mixed_precision", False)),
    )

    save_evaluation_outputs(
        metrics=metrics,
        confusion_matrix_data=details["confusion_matrix"],
        class_names=list(class_to_idx.keys()),
        output_dir=resolved_output_dir,
        prefix="test",
        save_plot=config["evaluation"].get("save_confusion_matrix", True),
    )

    summary = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "metrics": {k: v for k, v in metrics.items() if k != "classification_report"},
        "output_dir": str(resolved_output_dir.resolve()),
    }
    save_json(summary, resolved_output_dir / "test_summary.json")

    logger.info("Test metrics: %s", summary["metrics"])
    logger.info("Artifacts saved in: %s", summary["output_dir"])
    return summary


def run_inference(
    input_path: str | Path | None,
    checkpoint_path: str | Path | None = None,
    config_path: str | Path = "configs/config.json",
    overrides: Optional[Mapping[str, Any]] = None,
    output_dir: str | Path | None = None,
    input_image: Image.Image | None = None,
    image_id: str = "in_memory_image",
    predictor: Predictor | None = None,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Run inference programmatically on path or in-memory image and return summary."""
    if predictor is None:
        if checkpoint_path is None:
            raise ValueError("`checkpoint_path` is required when `predictor` is not provided.")
        config = load_config(config_path, overrides=overrides)
        device = resolve_device(config["runtime"]["device"])
        predictor = Predictor(config=config, checkpoint_path=checkpoint_path, device=device)
    else:
        config = dict(predictor.config)

    resolved_output_dir = None
    if save_outputs:
        if output_dir:
            resolved_output_dir = ensure_dir(output_dir)
        else:
            resolved_output_dir = prepare_stage_output_dir(config["output"], stage="infer")

    log_file = None
    if save_outputs and resolved_output_dir is not None and config["logging"].get("save_to_file", True):
        log_file = resolved_output_dir / "infer.log"
    logger = setup_logger("infer", level=config["logging"].get("level", "INFO"), log_file=log_file)

    if save_outputs and resolved_output_dir is not None:
        save_config(config, resolved_output_dir / "resolved_config.json")
    logger.info("Using device: %s", predictor.device)

    if input_image is not None:
        prediction = predictor.predict_pil_image(image=input_image, image_id=image_id)
        predictions = [prediction]
        if save_outputs and resolved_output_dir is not None:
            save_json(prediction, resolved_output_dir / "single_prediction.json")
        logger.info(
            "Prediction | image=%s | class=%s | confidence=%.4f",
            prediction["image_path"],
            prediction["predicted_class"],
            prediction["confidence"],
        )
    else:
        if input_path is None:
            raise ValueError("Either `input_path` or `input_image` must be provided.")

        input_path_obj = Path(input_path)
        if input_path_obj.is_file():
            prediction = predictor.predict_image(input_path_obj)
            predictions = [prediction]
            if save_outputs and resolved_output_dir is not None:
                save_json(prediction, resolved_output_dir / "single_prediction.json")
            logger.info(
                "Prediction | image=%s | class=%s | confidence=%.4f",
                prediction["image_path"],
                prediction["predicted_class"],
                prediction["confidence"],
            )
        elif input_path_obj.is_dir():
            predictions = predictor.predict_folder(input_path_obj)
            logger.info("Generated predictions for %d images.", len(predictions))
        else:
            raise FileNotFoundError(f"Input path not found: {input_path_obj}")

    if save_outputs and resolved_output_dir is not None:
        save_json({"predictions": predictions}, resolved_output_dir / "predictions.json")
        save_rows_to_csv(_predictions_to_csv_rows(predictions), resolved_output_dir / "predictions.csv")
        logger.info("Inference artifacts saved in: %s", resolved_output_dir)
    else:
        logger.info("Inference artifacts were not saved (save_outputs=False).")

    input_ref = image_id if input_image is not None else str(Path(input_path).resolve())
    checkpoint_ref = (
        str(Path(checkpoint_path).resolve())
        if checkpoint_path is not None
        else predictor.checkpoint_path
    )
    return {
        "input": input_ref,
        "checkpoint": checkpoint_ref,
        "num_predictions": len(predictions),
        "output_dir": str(resolved_output_dir.resolve()) if resolved_output_dir is not None else None,
        "predictions": predictions,
    }
