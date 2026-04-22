"""Image classification framework package."""

from .pipeline import load_inference_predictor, run_inference, run_test, run_training

__all__ = ["run_training", "run_test", "run_inference", "load_inference_predictor"]
