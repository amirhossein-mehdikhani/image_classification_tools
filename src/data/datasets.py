"""Dataset abstractions for folder-based image classification."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

from PIL import Image
from torch.utils.data import Dataset


def discover_classes(train_split_dir: str | Path) -> Dict[str, int]:
    """Build class-to-index mapping from train split folder names."""
    train_path = Path(train_split_dir)
    if not train_path.exists():
        raise FileNotFoundError(f"Training split directory not found: {train_path}")

    class_names = sorted([d.name for d in train_path.iterdir() if d.is_dir()])
    if not class_names:
        raise ValueError(f"No class folders found inside training split: {train_path}")
    return {class_name: idx for idx, class_name in enumerate(class_names)}


class FolderClassificationDataset(Dataset):
    """Dataset that reads classification images from class-named subfolders."""

    def __init__(
        self,
        root: str | Path,
        class_to_idx: Mapping[str, int],
        image_extensions: Sequence[str],
        transform: Callable | None = None,
    ) -> None:
        self.root = Path(root)
        self.class_to_idx = dict(class_to_idx)
        self.classes = sorted(class_to_idx.keys(), key=lambda name: class_to_idx[name])
        self.image_extensions = tuple(ext.lower() for ext in image_extensions)
        self.transform = transform
        self.samples = self._collect_samples()

        if not self.samples:
            raise ValueError(f"No images found in dataset split: {self.root}")

    def _is_valid_image(self, file_path: Path) -> bool:
        return file_path.suffix.lower() in self.image_extensions

    def _collect_samples(self) -> List[Tuple[str, int]]:
        if not self.root.exists():
            raise FileNotFoundError(f"Split directory not found: {self.root}")

        samples: List[Tuple[str, int]] = []
        for class_name, class_idx in self.class_to_idx.items():
            class_dir = self.root / class_name
            if not class_dir.exists() or not class_dir.is_dir():
                continue

            for file_path in sorted(class_dir.rglob("*")):
                if file_path.is_file() and self._is_valid_image(file_path):
                    samples.append((str(file_path), class_idx))

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, target = self.samples[index]
        with Image.open(img_path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)

        return image, target, img_path
