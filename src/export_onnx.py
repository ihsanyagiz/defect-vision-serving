"""Export trained PyTorch checkpoint to ONNX FP32 and quantized INT8 models."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

from src import DEFAULT_CONFIG_PATH, load_config
from src.dataset import create_dataloaders
from src.train import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class ImageCalibrationDataReader(CalibrationDataReader):
    """CalibrationDataReader feeding preprocessed image batches for static INT8 quantization."""

    def __init__(self, input_name: str, samples: list[np.ndarray]) -> None:
        self.input_name = input_name
        self._samples = iter(samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        sample = next(self._samples, None)
        if sample is None:
            return None
        return {self.input_name: sample}


def load_pytorch_model(checkpoint_path: Path, config: dict[str, Any]) -> tuple[torch.nn.Module, int]:
    """Load trained PyTorch model from checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Run `python -m src.train` first."
        )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_name = str(ckpt.get("model_name", config["model"]["name"]))
    classes = ckpt.get("classes", config["classes"])
    image_size = int(ckpt.get("image_size", config["model"]["image_size"]))

    model = build_model(model_name=model_name, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, image_size


def export_fp32_onnx(
    model: torch.nn.Module,
    image_size: int,
    output_path: Path,
    opset_version: int = 17,
) -> Path:
    """Export PyTorch model to ONNX FP32 and verify numerical parity."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_input,),
        str(output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"input": dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    logger.info("Exported FP32 ONNX to %s | max_abs_diff=%.6f", output_path, max_diff)
    if max_diff > 1e-3:
        logger.warning("FP32 ONNX parity delta is higher than expected: %.6f", max_diff)
    return output_path


def _collect_calibration_batches(
    config: dict[str, Any],
    image_size: int,
    max_samples: int,
    synthetic: bool,
) -> list[np.ndarray]:
    """Collect single-image calibration tensors for static INT8 quantization."""
    try:
        _, val_loader, _ = create_dataloaders(config, synthetic=synthetic)
        batches: list[np.ndarray] = []
        for images, _ in val_loader:
            for img in images:
                batches.append(img.unsqueeze(0).numpy().astype(np.float32))
                if len(batches) >= max_samples:
                    return batches
        if batches:
            return batches
    except Exception as exc:
        logger.warning("Falling back to synthetic calibration tensors (%s)", exc)

    rng = np.random.default_rng(int(config["training"]["seed"]))
    return [
        rng.standard_normal((1, 3, image_size, image_size), dtype=np.float32)
        for _ in range(min(max_samples, 32))
    ]


def quantize_onnx_model(
    fp32_path: Path,
    int8_path: Path,
    mode: str,
    config: dict[str, Any],
    image_size: int,
    synthetic: bool = False,
) -> Path:
    """Quantize FP32 ONNX model to INT8 using dynamic or static quantization."""
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_mode = mode.strip().lower()

    if normalized_mode == "dynamic":
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
    elif normalized_mode == "static":
        prep_path = fp32_path.with_name(f"{fp32_path.stem}_prep.onnx")
        quant_pre_process(str(fp32_path), str(prep_path))
        try:
            max_samples = int(config["onnx"].get("calibration_samples", 100))
            calibration_samples = _collect_calibration_batches(
                config=config,
                image_size=image_size,
                max_samples=max_samples,
                synthetic=synthetic,
            )
            reader = ImageCalibrationDataReader("input", calibration_samples)
            quantize_static(
                model_input=str(prep_path),
                model_output=str(int8_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
            )
        finally:
            if prep_path.exists():
                prep_path.unlink()
    else:
        raise ValueError(f"Unsupported quantization mode '{mode}'. Use 'dynamic' or 'static'.")

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    ratio = fp32_mb / max(int8_mb, 1e-6)
    logger.info(
        "Quantized (%s) ONNX saved to %s | FP32=%.2f MB -> INT8=%.2f MB (%.2fx smaller)",
        normalized_mode,
        int8_path,
        fp32_mb,
        int8_mb,
        ratio,
    )
    return int8_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export best.pt to ONNX FP32 and INT8.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.yaml")
    parser.add_argument(
        "--mode",
        choices=["dynamic", "static"],
        default=None,
        help="Override quantization mode from config.yaml",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic calibration data for static quantization",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = config["paths"]
    onnx_cfg = config["onnx"]

    model, image_size = load_pytorch_model(Path(paths["best_checkpoint"]), config)
    fp32_path = export_fp32_onnx(
        model=model,
        image_size=image_size,
        output_path=Path(paths["onnx_fp32"]),
        opset_version=int(onnx_cfg.get("opset_version", 17)),
    )
    mode = args.mode or str(onnx_cfg.get("quantization_mode", "dynamic"))
    quantize_onnx_model(
        fp32_path=fp32_path,
        int8_path=Path(paths["onnx_int8"]),
        mode=mode,
        config=config,
        image_size=image_size,
        synthetic=args.synthetic,
    )


if __name__ == "__main__":
    main()
