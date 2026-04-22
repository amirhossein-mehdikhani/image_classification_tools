"""Device selection helpers."""

from __future__ import annotations

import torch


def resolve_device(requested_device: str) -> torch.device:
    """Resolve device keyword to a torch.device instance."""
    requested = requested_device.lower()

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        return torch.device("cuda")

    if requested == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS was requested but is not available on this machine.")
        return torch.device("mps")

    return torch.device("cpu")
