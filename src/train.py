"""PyTorch fine-tuning pipeline for NEU Surface Defect classification."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import random
from typing import Any

import numpy as np
import timm
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src import DEFAULT_CONFIG_PATH, load_config
from src.dataset import create_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Instantiate a classification backbone from timm.

    ``exportable=True`` makes timm pick ONNX-friendly layer implementations (e.g. plain
    activations and static padding instead of custom autograd/JIT variants). It changes
    layer implementations only, not parameters, so checkpoints stay interchangeable.
    Older timm releases or custom entrypoints that reject the flag fall back to defaults.
    """
    try:
        return timm.create_model(
            model_name, pretrained=pretrained, num_classes=num_classes, exportable=True
        )
    except TypeError as exc:
        logger.warning(
            "timm.create_model rejected exportable=True for '%s' (%s); using defaults.",
            model_name,
            exc,
        )
        return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float]:
    """Run one training epoch and return (average_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate model on validation/test loader and return (average_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


@torch.no_grad()
def evaluate_per_class(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
    num_classes: int,
) -> tuple[list[int], list[int]]:
    """Return per-class (correct_counts, total_counts) over a loader."""
    model.eval()
    correct = torch.zeros(num_classes, dtype=torch.long)
    totals = torch.zeros(num_classes, dtype=torch.long)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        preds = model(images).argmax(dim=1).cpu()
        labels = labels.cpu()
        totals += torch.bincount(labels, minlength=num_classes)
        correct += torch.bincount(labels[preds == labels], minlength=num_classes)

    return correct.tolist(), totals.tolist()


def log_per_class_accuracy(
    split_name: str,
    classes: list[str],
    correct: list[int],
    totals: list[int],
) -> None:
    """Log a per-class accuracy table for the given split."""
    width = max(len(name) for name in classes)
    logger.info("Per-class %s accuracy:", split_name)
    for name, n_correct, n_total in zip(classes, correct, totals):
        if n_total == 0:
            logger.info("  %-*s | n/a (no samples)", width, name)
            continue
        logger.info(
            "  %-*s | acc=%.4f (%d/%d)", width, name, n_correct / n_total, n_correct, n_total
        )


def train(
    config: dict[str, Any],
    epochs_override: int | None = None,
    synthetic: bool = False,
    pretrained_override: bool | None = None,
) -> Path:
    """Execute full fine-tuning loop and save best checkpoint to models/best.pt."""
    train_cfg = config["training"]
    model_cfg = config["model"]
    classes: list[str] = config["classes"]

    set_seed(int(train_cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s", device)

    train_loader, val_loader, test_loader = create_dataloaders(config, synthetic=synthetic)

    pretrained = bool(model_cfg["pretrained"]) if pretrained_override is None else pretrained_override
    model = build_model(
        model_name=str(model_cfg["name"]),
        num_classes=len(classes),
        pretrained=pretrained,
    ).to(device)

    epochs = int(epochs_override if epochs_override is not None else train_cfg["epochs"])
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    checkpoint_path = Path(config["paths"]["best_checkpoint"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler=scaler
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f",
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": str(model_cfg["name"]),
                    "classes": classes,
                    "image_size": int(model_cfg["image_size"]),
                    "mean": list(model_cfg["mean"]),
                    "std": list(model_cfg["std"]),
                    "val_accuracy": best_val_acc,
                    "epoch": epoch,
                },
                checkpoint_path,
            )
            logger.info("Saved new best checkpoint to %s (val_acc=%.4f)", checkpoint_path, best_val_acc)

    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    val_correct, val_totals = evaluate_per_class(model, val_loader, device, len(classes))
    log_per_class_accuracy("validation (best checkpoint)", classes, val_correct, val_totals)

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    logger.info("Final Test Evaluation | test_loss=%.4f test_acc=%.4f", test_loss, test_acc)
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NEU Surface Defect classifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic data for pipeline smoke testing",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable pretrained weights download",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    train(
        config=config,
        epochs_override=args.epochs,
        synthetic=args.synthetic,
        pretrained_override=False if args.no_pretrained else None,
    )


if __name__ == "__main__":
    main()
