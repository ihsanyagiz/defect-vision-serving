"""Export trained PyTorch checkpoint to ONNX FP32 and quantized INT8 models."""

from __future__ import annotations

import argparse
import inspect
import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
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

INPUT_NAME = "input"
OUTPUT_NAME = "logits"

# Restricting static quantization to compute-heavy ops keeps accuracy high for CNNs:
# Conv/Gemm carry nearly all FLOPs, while quantizing elementwise ops (Add, Mul,
# HardSigmoid in squeeze-excite blocks) adds error with little speed benefit.
STATIC_QUANT_OP_TYPES: list[str] = ["Conv", "Gemm"]

# Minimum FP32 vs INT8 top-1 agreement on calibration data before a warning is raised.
MIN_TOP1_AGREEMENT = 0.95


class ImageCalibrationDataReader(CalibrationDataReader):
    """CalibrationDataReader feeding preprocessed image batches for static INT8 quantization."""

    def __init__(self, input_name: str, samples: list[np.ndarray]) -> None:
        self.input_name = input_name
        self._data = samples
        self._samples = iter(samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        sample = next(self._samples, None)
        if sample is None:
            return None
        return {self.input_name: sample}

    def rewind(self) -> None:
        """Restart iteration from the first calibration sample."""
        self._samples = iter(self._data)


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
    model.float().eval()
    return model, image_size


def _filter_supported_kwargs(func: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop keyword arguments that the installed version of ``func`` does not accept."""
    params = inspect.signature(func).parameters
    return {key: value for key, value in kwargs.items() if key in params}


def _run_torch_onnx_export(
    model: torch.nn.Module,
    image_size: int,
    output_path: Path,
    opset_version: int,
) -> None:
    """Export with the TorchScript exporter, falling back to the dynamo exporter.

    PyTorch >= 2.9 switched the default of ``torch.onnx.export`` to ``dynamo=True``.
    The TorchScript exporter is requested explicitly because it honors the target opset
    and produces a compact, constant-folded Conv/Gemm graph that quantizes cleanly.
    If it is unavailable or fails, the dynamo exporter is used with a dynamic batch dim.
    """
    export_params = inspect.signature(torch.onnx.export).parameters
    supports_dynamo = "dynamo" in export_params

    legacy_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": [INPUT_NAME],
        "output_names": [OUTPUT_NAME],
        "dynamic_axes": {INPUT_NAME: {0: "batch_size"}, OUTPUT_NAME: {0: "batch_size"}},
    }
    if supports_dynamo:
        legacy_kwargs["dynamo"] = False

    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    try:
        with torch.no_grad():
            torch.onnx.export(model, (dummy_input,), str(output_path), **legacy_kwargs)
        return
    except Exception as exc:
        if not supports_dynamo:
            raise
        logger.warning("TorchScript ONNX exporter failed (%s); retrying with dynamo exporter.", exc)
        output_path.unlink(missing_ok=True)

    # torch.export specializes size-1 dims, so trace with batch 2 to keep the batch dynamic.
    from torch.export import Dim

    batch_dim = Dim("batch_size", min=1, max=1024)
    dynamo_input = torch.randn(2, 3, image_size, image_size, dtype=torch.float32)
    dynamo_kwargs = _filter_supported_kwargs(
        torch.onnx.export,
        {
            "dynamo": True,
            "opset_version": opset_version,
            "input_names": [INPUT_NAME],
            "output_names": [OUTPUT_NAME],
            "dynamic_shapes": ({0: batch_dim},),
            "optimize": True,
            "external_data": False,
        },
    )
    with torch.no_grad():
        result = torch.onnx.export(model, (dynamo_input,), str(output_path), **dynamo_kwargs)
    # Some 2.5.x releases return an ONNXProgram without writing the file when f is given.
    if not output_path.exists() and result is not None and hasattr(result, "save"):
        result.save(str(output_path))


def _get_io_names(model_path: Path) -> tuple[str, str]:
    """Return (input_name, output_name) of a single-input, single-output ONNX model."""
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return session.get_inputs()[0].name, session.get_outputs()[0].name


def export_fp32_onnx(
    model: torch.nn.Module,
    image_size: int,
    output_path: Path,
    opset_version: int = 17,
) -> Path:
    """Export PyTorch model to ONNX FP32 and verify numerical parity with a batch of 2."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().float().eval()

    _run_torch_onnx_export(model, image_size, output_path, opset_version)

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    exported_opset = next(
        (op.version for op in onnx_model.opset_import if op.domain in ("", "ai.onnx")),
        None,
    )

    # A batch of 2 also verifies that the batch dimension was exported as dynamic.
    verify_input = torch.randn(2, 3, image_size, image_size, dtype=torch.float32)
    with torch.no_grad():
        torch_out = model(verify_input).numpy()

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    ort_out = session.run([output_name], {input_name: verify_input.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    logger.info(
        "Exported FP32 ONNX to %s | opset=%s | max_abs_diff=%.6f",
        output_path,
        exported_opset,
        max_diff,
    )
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
                batches.append(np.ascontiguousarray(img.unsqueeze(0).numpy(), dtype=np.float32))
                if len(batches) >= max_samples:
                    return batches
        if batches:
            return batches
    except Exception as exc:
        logger.warning(
            "Could not load real calibration images (%s). Falling back to random tensors; "
            "the INT8 model will be poorly calibrated and should not be deployed.",
            exc,
        )

    rng = np.random.default_rng(int(config["training"]["seed"]))
    return [
        rng.standard_normal((1, 3, image_size, image_size), dtype=np.float32)
        for _ in range(min(max_samples, 32))
    ]


def _preprocess_for_static_quantization(fp32_path: Path, prep_path: Path) -> Path:
    """Run ORT quantization pre-processing, degrading gracefully if a stage fails.

    Pre-processing (graph optimization + shape inference) lets the quantizer fuse
    Conv+BatchNorm and annotate every tensor shape. Symbolic shape inference is the
    most fragile stage, so it is skipped on retry before giving up on pre-processing.
    """
    attempts: list[tuple[str, dict[str, bool]]] = [
        ("full", {}),
        ("without symbolic shape inference", {"skip_symbolic_shape": True}),
    ]
    for label, kwargs in attempts:
        try:
            quant_pre_process(str(fp32_path), str(prep_path), **kwargs)
            logger.info("Quantization pre-processing succeeded (%s).", label)
            return prep_path
        except Exception as exc:
            logger.warning("Quantization pre-processing failed (%s): %s", label, exc)
    logger.warning("Quantizing the raw FP32 graph without pre-processing.")
    return fp32_path


def _top1_agreement(
    fp32_path: Path,
    int8_path: Path,
    samples: list[np.ndarray],
) -> float:
    """Fraction of samples on which FP32 and INT8 models predict the same class."""
    fp32_session = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    int8_session = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    fp32_in = fp32_session.get_inputs()[0].name
    int8_in = int8_session.get_inputs()[0].name

    matches = 0
    for sample in samples:
        fp32_pred = int(np.argmax(fp32_session.run(None, {fp32_in: sample})[0], axis=1)[0])
        int8_pred = int(np.argmax(int8_session.run(None, {int8_in: sample})[0], axis=1)[0])
        matches += int(fp32_pred == int8_pred)
    return matches / max(len(samples), 1)


def _find_sensitive_nodes_to_exclude(
    model_path: Path,
    exclude_se: bool = True,
    exclude_depthwise: bool = True,
) -> list[str]:
    """Identify PTQ-sensitive Conv nodes (Squeeze-and-Excite and depthwise convs).

    MobileNetV3 SE blocks (se.conv_reduce / se.conv_expand) and depthwise convolutions
    account for a tiny fraction of model parameters but exhibit extreme channel scale
    ratios under post-training INT8 quantization. Leaving them in FP32 preserves ~99-100%
    accuracy while keeping heavy pointwise/standard Conv and Gemm layers in INT8.
    """
    if not exclude_se and not exclude_depthwise:
        return []

    model = onnx.load(str(model_path))
    excluded: list[str] = []
    for node in model.graph.node:
        if node.op_type != "Conv" or not node.name:
            continue

        name_lower = node.name.lower()
        inputs_lower = " ".join(node.input).lower()
        is_se = "/se/" in name_lower or ".se." in inputs_lower or "se.conv_" in inputs_lower

        is_depthwise = False
        if exclude_depthwise:
            for attr in node.attribute:
                if attr.name == "group" and attr.i > 1:
                    is_depthwise = True
                    break

        if (exclude_se and is_se) or (exclude_depthwise and is_depthwise):
            excluded.append(node.name)
    return excluded


def _quantize_static_qdq(
    fp32_path: Path,
    int8_path: Path,
    config: dict[str, Any],
    image_size: int,
    synthetic: bool,
) -> None:
    """Static INT8 QDQ quantization tuned for CNN backbones (Conv + Gemm)."""
    onnx_cfg = config["onnx"]
    max_samples = int(onnx_cfg.get("calibration_samples", 100))
    per_channel = bool(onnx_cfg.get("per_channel", True))
    reduce_range = bool(onnx_cfg.get("reduce_range", False))
    exclude_se = bool(onnx_cfg.get("exclude_se_nodes", True))
    exclude_depthwise = bool(onnx_cfg.get("exclude_depthwise_conv", True))

    calibration_samples = _collect_calibration_batches(
        config=config,
        image_size=image_size,
        max_samples=max_samples,
        synthetic=synthetic,
    )
    logger.info(
        "Static QDQ quantization | ops=%s | per_channel=%s | reduce_range=%s | calib_samples=%d",
        STATIC_QUANT_OP_TYPES,
        per_channel,
        reduce_range,
        len(calibration_samples),
    )

    prep_path = fp32_path.with_name(f"{fp32_path.stem}_prep.onnx")
    try:
        model_input = _preprocess_for_static_quantization(fp32_path, prep_path)
        nodes_to_exclude = _find_sensitive_nodes_to_exclude(
            model_input,
            exclude_se=exclude_se,
            exclude_depthwise=exclude_depthwise,
        )
        if nodes_to_exclude:
            logger.info(
                "Excluding %d PTQ-sensitive Conv nodes (exclude_se=%s, exclude_depthwise=%s).",
                len(nodes_to_exclude),
                exclude_se,
                exclude_depthwise,
            )
        input_name, _ = _get_io_names(model_input)
        reader = ImageCalibrationDataReader(input_name, calibration_samples)
        quantize_static(
            model_input=str(model_input),
            model_output=str(int8_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=STATIC_QUANT_OP_TYPES,
            nodes_to_exclude=nodes_to_exclude or None,
            # Per-channel weight scales are essential for CNN quantization fidelity.
            per_channel=per_channel,
            reduce_range=reduce_range,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={
                "ActivationSymmetric": False,
                "WeightSymmetric": True,
            },
        )
    finally:
        if prep_path.exists():
            prep_path.unlink()

    onnx.checker.check_model(onnx.load(str(int8_path)))
    agreement = _top1_agreement(fp32_path, int8_path, calibration_samples)
    logger.info("FP32 vs INT8 top-1 agreement on calibration set: %.4f", agreement)
    if agreement < MIN_TOP1_AGREEMENT:
        logger.warning(
            "INT8 top-1 agreement %.4f is below %.2f. Consider more calibration samples, "
            "onnx.reduce_range=true (x86 CPUs without VNNI), or dynamic mode.",
            agreement,
            MIN_TOP1_AGREEMENT,
        )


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
        _quantize_static_qdq(
            fp32_path=fp32_path,
            int8_path=int8_path,
            config=config,
            image_size=image_size,
            synthetic=synthetic,
        )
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
    mode = args.mode or str(onnx_cfg.get("quantization_mode", "static"))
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
