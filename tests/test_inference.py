"""Unit tests for image preprocessing, softmax, and ONNX Runtime inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
import pytest

from app.inference import DEFAULT_CLASSES, ONNXDefectClassifier, preprocess_image, softmax


def build_dummy_onnx_model(output_path: Path, num_classes: int = 7, image_size: int = 224) -> Path:
    """Create a valid minimal ONNX classification graph: GlobalAveragePool -> Flatten -> Gemm."""
    rng = np.random.default_rng(42)
    weights = rng.standard_normal((num_classes, 3), dtype=np.float32)
    bias = np.linspace(0.1, 0.6, num_classes, dtype=np.float32)

    w_init = numpy_helper.from_array(weights, name="W")
    b_init = numpy_helper.from_array(bias, name="B")

    gap_node = helper.make_node("GlobalAveragePool", inputs=["input"], outputs=["gap_out"])
    flatten_node = helper.make_node("Flatten", inputs=["gap_out"], outputs=["flat_out"], axis=1)
    gemm_node = helper.make_node(
        "Gemm",
        inputs=["flat_out", "W", "B"],
        outputs=["logits"],
        transB=1,
    )

    graph = helper.make_graph(
        nodes=[gap_node, flatten_node, gemm_node],
        name="dummy_defect_classifier",
        inputs=[
            helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch_size", 3, image_size, image_size])
        ],
        outputs=[
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch_size", num_classes])
        ],
        initializer=[w_init, b_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(output_path))
    return output_path


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_preprocess_image_shape_and_dtype(mode: str) -> None:
    """Preprocessing converts RGB/grayscale/RGBA images to (1, 3, 224, 224) float32 tensors."""
    img = Image.new(mode, (300, 180), color=128 if mode == "L" else (128, 64, 32))
    tensor = preprocess_image(img, image_size=224)

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()


def test_preprocess_image_normalization_values() -> None:
    """Zero-valued image should normalize to -mean / std per channel."""
    img = Image.new("RGB", (64, 64), color=(0, 0, 0))
    mean = (0.5, 0.25, 0.1)
    std = (0.5, 0.5, 0.2)
    tensor = preprocess_image(img, image_size=32, mean=mean, std=std)

    expected = np.array([-m / s for m, s in zip(mean, std, strict=True)], dtype=np.float32)
    np.testing.assert_allclose(tensor[0, :, 0, 0], expected, atol=1e-5)


def test_softmax_numerical_stability() -> None:
    """Softmax remains finite and sums to 1.0 even for large logits."""
    logits = np.array([[1000.0, 1001.0, 999.0]], dtype=np.float32)
    probs = softmax(logits)

    assert probs.shape == (1, 3)
    assert np.isfinite(probs).all()
    assert np.isclose(float(probs.sum()), 1.0, atol=1e-6)
    assert int(np.argmax(probs[0])) == 1


def test_onnx_classifier_output_shape_and_prediction(tmp_path: Path) -> None:
    """ONNXDefectClassifier executes a real ONNX Runtime session and returns valid 7-class output."""
    num_classes = len(DEFAULT_CLASSES)
    model_path = build_dummy_onnx_model(
        tmp_path / "model_int8.onnx", num_classes=num_classes, image_size=224
    )
    classifier = ONNXDefectClassifier(model_path=model_path, classes=list(DEFAULT_CLASSES), image_size=224)

    assert classifier.is_loaded
    assert "CPUExecutionProvider" in classifier.active_providers

    sample_tensor = np.zeros((2, 3, 224, 224), dtype=np.float32)
    raw_logits = classifier.predict_tensor(sample_tensor)
    assert raw_logits.shape == (2, num_classes)

    img = Image.new("RGB", (200, 200), color=(90, 110, 130))
    result = classifier.predict(img, top_k=3)

    assert result.predicted_class in DEFAULT_CLASSES
    assert 0.0 <= result.confidence <= 1.0
    assert result.inference_time_ms >= 0.0
    assert len(result.probabilities) == num_classes
    assert np.isclose(sum(result.probabilities.values()), 1.0, atol=1e-5)
    assert len(result.top_k) == 3
    assert result.top_k[0][0] == result.predicted_class
