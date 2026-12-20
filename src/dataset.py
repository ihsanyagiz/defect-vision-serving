"""NEU Surface Defect dataset loading, augmentation, and stratified splitting."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
import re
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Prefix mapping used in classic flat NEU-CLS archives
NEU_PREFIX_MAP: dict[str, str] = {
    "cr_": "crazing",
    "in_": "inclusion",
    "pa_": "patches",
    "ps_": "pitted_surface",
    "rs_": "rolled-in_scale",
    "sc_": "scratches",
}


@dataclass(frozen=True)
class Sample:
    """Single labeled image sample."""

    path: Path
    label: int


def get_transforms(
    image_size: int,
    mean: list[float] | tuple[float, ...],
    std: list[float] | tuple[float, ...],
    is_train: bool,
) -> transforms.Compose:
    """Build torchvision transform pipeline for training or evaluation."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def _normalize_name(name: str) -> str:
    """Lowercase a name and unify separators so 'Rolled-in Scale' == 'rolled_in_scale'."""
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def _match_class_name(raw_name: str, class_to_idx: dict[str, int]) -> int | None:
    """Resolve a directory name or image filename to a known class index.

    Resolution order:
      1. Exact class name (e.g. directory ``rolled-in_scale``).
      2. Full class-name prefix used by Kaggle NEU-DET filenames
         (e.g. ``crazing_1.jpg``, ``pitted_surface_12.jpg``, ``rolled-in_scale_5.jpg``).
         Longer class names are tried first and the match must end on a non-letter
         boundary, so a class name never matches a longer, unrelated word.
      3. Classic NEU-CLS short prefixes (e.g. ``Cr_1.bmp``, ``RS-42.jpg``).
    """
    stem = raw_name.strip()
    if Path(stem).suffix.lower() in IMAGE_EXTENSIONS:
        stem = Path(stem).stem
    normalized = _normalize_name(stem)
    if not normalized:
        return None

    normalized_classes = {_normalize_name(name): idx for name, idx in class_to_idx.items()}
    if normalized in normalized_classes:
        return normalized_classes[normalized]

    for cls_name in sorted(normalized_classes, key=len, reverse=True):
        boundary_char = normalized[len(cls_name) : len(cls_name) + 1]
        if normalized.startswith(cls_name) and not boundary_char.isalpha():
            return normalized_classes[cls_name]

    for prefix, cls_name in NEU_PREFIX_MAP.items():
        target = _normalize_name(cls_name)
        if normalized.startswith(prefix) and target in normalized_classes:
            return normalized_classes[target]
    return None


def discover_samples(data_dir: str | Path, classes: list[str]) -> list[Sample]:
    """Discover labeled images from standard NEU-DET or ImageFolder directory layouts.

    Supported layouts:
      1. ``data_dir/<class_name>/*.jpg``
      2. ``data_dir/train/images/<class_name>/*.jpg`` (and ``validation/images/...``)
      3. Flat directory with Kaggle NEU-DET filenames (e.g., ``crazing_1.jpg``,
         ``rolled-in_scale_5.jpg``) or classic NEU prefixes (e.g., ``Cr_1.bmp``, ``Sc_42.jpg``)
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    class_to_idx = {name.lower(): idx for idx, name in enumerate(classes)}
    samples: list[Sample] = []

    for img_path in sorted(root.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label = _match_class_name(img_path.parent.name, class_to_idx)
        if label is None:
            label = _match_class_name(img_path.name, class_to_idx)
        if label is not None:
            samples.append(Sample(path=img_path, label=label))

    if not samples:
        raise RuntimeError(
            f"No labeled images found under {root}. "
            f"Expected subdirectories or prefixes matching classes: {classes}"
        )
    return samples


def stratified_split(
    samples: list[Sample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Perform deterministic stratified train/val/test split."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-5):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    by_class: dict[int, list[Sample]] = defaultdict(list)
    for sample in samples:
        by_class[sample.label].append(sample)

    rng = random.Random(seed)
    train_set: list[Sample] = []
    val_set: list[Sample] = []
    test_set: list[Sample] = []

    for label in sorted(by_class):
        cls_samples = list(by_class[label])
        rng.shuffle(cls_samples)
        n_total = len(cls_samples)
        n_train = max(1, int(round(n_total * train_ratio)))
        n_val = max(1, int(round(n_total * val_ratio))) if n_total >= 3 else 0
        if n_train + n_val >= n_total and n_total >= 3:
            n_train = max(1, n_total - n_val - 1)

        train_set.extend(cls_samples[:n_train])
        val_set.extend(cls_samples[n_train : n_train + n_val])
        test_set.extend(cls_samples[n_train + n_val :])

    rng.shuffle(train_set)
    rng.shuffle(val_set)
    rng.shuffle(test_set)
    return train_set, val_set, test_set


class NEUDefectDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch Dataset for NEU Surface Defect classification."""

    def __init__(
        self,
        samples: list[Sample],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        with Image.open(sample.path) as img:
            rgb_img = img.convert("RGB")
        tensor = self.transform(rgb_img) if self.transform else transforms.ToTensor()(rgb_img)
        return tensor, sample.label


class SyntheticDefectDataset(Dataset[tuple[torch.Tensor, int]]):
    """Synthetic dataset for smoke-testing training, export, and benchmarking."""

    def __init__(
        self,
        num_samples: int,
        num_classes: int,
        image_size: int,
        seed: int = 42,
    ) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.randn(num_samples, 3, image_size, image_size, generator=generator)
        self.labels = torch.randint(0, num_classes, (num_samples,), generator=generator)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], int(self.labels[index].item())


def create_dataloaders(
    config: dict[str, Any],
    data_dir: str | Path | None = None,
    synthetic: bool = False,
) -> tuple[DataLoader[tuple[torch.Tensor, int]], DataLoader[tuple[torch.Tensor, int]], DataLoader[tuple[torch.Tensor, int]]]:
    """Create train, validation, and test DataLoaders from configuration."""
    model_cfg = config["model"]
    train_cfg = config["training"]
    classes: list[str] = config["classes"]
    image_size = int(model_cfg["image_size"])
    batch_size = int(train_cfg["batch_size"])
    seed = int(train_cfg["seed"])

    if synthetic:
        num_classes = len(classes)
        train_ds: Dataset[tuple[torch.Tensor, int]] = SyntheticDefectDataset(
            num_samples=48, num_classes=num_classes, image_size=image_size, seed=seed
        )
        val_ds: Dataset[tuple[torch.Tensor, int]] = SyntheticDefectDataset(
            num_samples=18, num_classes=num_classes, image_size=image_size, seed=seed + 1
        )
        test_ds: Dataset[tuple[torch.Tensor, int]] = SyntheticDefectDataset(
            num_samples=18, num_classes=num_classes, image_size=image_size, seed=seed + 2
        )
        num_workers = 0
    else:
        resolved_dir = Path(data_dir) if data_dir is not None else Path(config["paths"]["data_dir"])
        samples = discover_samples(resolved_dir, classes)
        train_samples, val_samples, test_samples = stratified_split(
            samples=samples,
            train_ratio=float(train_cfg["train_ratio"]),
            val_ratio=float(train_cfg["val_ratio"]),
            test_ratio=float(train_cfg["test_ratio"]),
            seed=seed,
        )
        train_tf = get_transforms(image_size, model_cfg["mean"], model_cfg["std"], is_train=True)
        eval_tf = get_transforms(image_size, model_cfg["mean"], model_cfg["std"], is_train=False)
        train_ds = NEUDefectDataset(train_samples, transform=train_tf)
        val_ds = NEUDefectDataset(val_samples, transform=eval_tf)
        test_ds = NEUDefectDataset(test_samples, transform=eval_tf)
        num_workers = int(train_cfg.get("num_workers", 0))

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
