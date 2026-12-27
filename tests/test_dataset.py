"""Tests for dataset discovery, splitting, and train/serve preprocessing parity."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from app.inference import DEFAULT_CLASSES, preprocess_image
from src import load_config
from src.dataset import Sample, discover_samples, get_transforms, stratified_split

CLASSES = list(DEFAULT_CLASSES)


def _samples(per_class: int) -> list[Sample]:
    return [
        Sample(Path(f"{name}_{i}.jpg"), label)
        for label, name in enumerate(CLASSES)
        for i in range(per_class)
    ]


def test_split_is_disjoint_complete_and_stratified() -> None:
    samples = _samples(300)
    splits = stratified_split(samples)

    paths = [{s.path for s in split} for split in splits]
    assert paths[0].isdisjoint(paths[1])
    assert paths[0].isdisjoint(paths[2])
    assert paths[1].isdisjoint(paths[2])
    assert set.union(*paths) == {s.path for s in samples}
    for split, expected in zip(splits, (210, 45, 45), strict=True):
        assert Counter(s.label for s in split) == dict.fromkeys(range(len(CLASSES)), expected)


def test_split_is_deterministic_per_seed() -> None:
    samples = _samples(20)
    assert stratified_split(samples, seed=1) == stratified_split(samples, seed=1)
    assert stratified_split(samples, seed=1) != stratified_split(samples, seed=2)


@pytest.mark.parametrize("per_class", [3, 4, 5])
def test_small_classes_reach_every_split(per_class: int) -> None:
    for split in stratified_split(_samples(per_class)):
        assert {s.label for s in split} == set(range(len(CLASSES)))


def test_split_rejects_bad_ratios() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        stratified_split(_samples(3), 0.8, 0.3, 0.1)


@pytest.mark.parametrize(
    ("relative_path", "expected"),
    [
        ("crazing/anything.jpg", "crazing"),
        ("train/images/rolled-in_scale/x_1.jpg", "rolled-in_scale"),
        ("Rolled-in Scale/x.png", "rolled-in_scale"),
        ("flat/pitted_surface_12.jpg", "pitted_surface"),
        ("flat/RS_42.bmp", "rolled-in_scale"),
        ("non_steel/non_steel_1.jpg", "non_steel"),
        ("flat/unknown_1.jpg", None),
        ("flat/scratcheser.jpg", None),
        ("crazing/annotation.xml", None),
    ],
)
def test_discover_samples_layouts(tmp_path: Path, relative_path: str, expected: str | None) -> None:
    # A known sample keeps discovery from failing when the case itself yields nothing.
    for path in (tmp_path / "patches" / "known.jpg", tmp_path / relative_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    found = {s.path.relative_to(tmp_path).as_posix(): CLASSES[s.label] for s in discover_samples(tmp_path, CLASSES)}
    assert found.pop("patches/known.jpg") == "patches"
    assert found == ({relative_path: expected} if expected else {})


def test_discover_samples_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_samples(tmp_path / "missing", CLASSES)
    with pytest.raises(RuntimeError, match="No labeled images"):
        discover_samples(tmp_path, CLASSES)


@pytest.mark.parametrize("size", [(200, 200), (1000, 700), (64, 90)])
def test_training_and_serving_preprocessing_match(size: tuple[int, int]) -> None:
    pixels = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    model_cfg = load_config()["model"]
    transform = get_transforms(224, model_cfg["mean"], model_cfg["std"], is_train=False)

    served = preprocess_image(image, 224, model_cfg["mean"], model_cfg["std"])
    np.testing.assert_allclose(served[0], transform(image).numpy(), atol=1e-6)


def test_config_classes_match_serving_defaults() -> None:
    config = load_config()
    assert config["classes"] == CLASSES
    assert config["model"]["num_classes"] == len(CLASSES)
