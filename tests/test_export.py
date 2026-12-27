"""Tests for ONNX export and the safety checks around static INT8 quantization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from PIL import Image
import pytest
import torch
from torch import nn

from app.inference import ONNXDefectClassifier
from src import export_onnx, load_config
from src.export_onnx import QuantizationQualityError, export_fp32_onnx, quantize_onnx_model

IMAGE_SIZE = 32


@pytest.fixture()
def config(tmp_path: Path) -> dict[str, Any]:
    cfg = load_config()
    cfg["model"]["image_size"] = IMAGE_SIZE
    cfg["paths"]["data_dir"] = str(tmp_path / "data")
    cfg["training"]["num_workers"] = 0
    cfg["onnx"]["calibration_samples"] = 10
    return cfg


@pytest.fixture()
def dataset_dir(config: dict[str, Any]) -> Path:
    """Six images per class, each filled with a single value that identifies the file."""
    root = Path(config["paths"]["data_dir"])
    value = 0
    for name in config["classes"]:
        (root / name).mkdir(parents=True)
        for i in range(6):
            Image.new("L", (40, 40), color=value * 5).save(root / name / f"{i}.png")
            value += 1
    return root


@pytest.fixture()
def fp32_path(tmp_path: Path, config: dict[str, Any]) -> Path:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, len(config["classes"])),
    )
    return export_fp32_onnx(model, IMAGE_SIZE, tmp_path / "models" / "fp32.onnx")


def test_static_quantization_produces_servable_int8_model(
    fp32_path: Path, config: dict[str, Any], dataset_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Agreement of an untrained model is arbitrary; the gate has its own test below.
    monkeypatch.setattr(export_onnx, "_top1_agreement", lambda *_: 1.0)
    int8_path = fp32_path.with_name("int8.onnx")
    quantize_onnx_model(fp32_path, int8_path, "static", config)

    op_types = {node.op_type for node in onnx.load(str(int8_path)).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= op_types
    assert ONNXDefectClassifier(int8_path, config["classes"], IMAGE_SIZE).is_loaded
    assert {p.name for p in fp32_path.parent.iterdir()} == {"fp32.onnx", "int8.onnx"}


def test_calibration_and_verification_samples_are_disjoint_and_unaugmented(
    config: dict[str, Any], dataset_dir: Path
) -> None:
    calibration, verification = export_onnx._collect_quantization_samples(config, 100, False)

    # Each image is one constant value. Augmentation (rotation fill, jitter) would break that.
    assert all(np.ptp(s[0], axis=(1, 2)).max() < 1e-6 for s in calibration)
    calibration_ids = {round(float(s[0, 0, 0, 0]), 4) for s in calibration}
    verification_ids = {round(float(s[0, 0, 0, 0]), 4) for s in verification}
    assert len(calibration_ids) == len(calibration)
    assert calibration_ids.isdisjoint(verification_ids)


def test_static_quantization_fails_without_data(fp32_path: Path, config: dict[str, Any]) -> None:
    """Missing data must not silently yield a model calibrated on random noise."""
    int8_path = fp32_path.with_name("int8.onnx")
    with pytest.raises(FileNotFoundError):
        quantize_onnx_model(fp32_path, int8_path, "static", config)
    assert not int8_path.exists()


def test_low_agreement_rejects_model_and_keeps_previous_one(
    fp32_path: Path, config: dict[str, Any], dataset_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(export_onnx, "_top1_agreement", lambda *_: 0.5)
    int8_path = fp32_path.with_name("int8.onnx")
    int8_path.write_bytes(b"previous model")
    with pytest.raises(QuantizationQualityError, match="0.5000"):
        quantize_onnx_model(fp32_path, int8_path, "static", config)
    assert int8_path.read_bytes() == b"previous model"
    assert {p.name for p in fp32_path.parent.iterdir()} == {"fp32.onnx", "int8.onnx"}


def test_synthetic_mode_needs_no_data(fp32_path: Path, config: dict[str, Any]) -> None:
    int8_path = fp32_path.with_name("int8.onnx")
    quantize_onnx_model(fp32_path, int8_path, "static", config, synthetic=True)
    assert int8_path.exists()


def test_unknown_mode_is_rejected(fp32_path: Path, config: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="Unsupported quantization mode"):
        quantize_onnx_model(fp32_path, fp32_path.with_name("x.onnx"), "int4", config)
