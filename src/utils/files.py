"""Filesystem helper utilities."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping


def ensure_dir(path: str | Path) -> Path:
    """Create directory if needed and return it."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(data: Mapping[str, Any], path: str | Path) -> None:
    """Write mapping as pretty JSON."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_rows_to_csv(rows: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    """Save iterable of dictionaries to CSV."""
    rows = list(rows)
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        file_path.write_text("", encoding="utf-8")
        return

    fieldnames = list(rows[0].keys())
    with file_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_stage_output_dir(output_cfg: Mapping[str, Any], stage: str) -> Path:
    """Create output folder for a pipeline stage."""
    root = ensure_dir(output_cfg["root"])
    experiment_name = output_cfg.get("experiment_name", "experiment")
    timestamped = bool(output_cfg.get("timestamped", True))

    if timestamped:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{experiment_name}_{stage}_{stamp}"
    else:
        run_name = f"{experiment_name}_{stage}"

    return ensure_dir(root / run_name)
