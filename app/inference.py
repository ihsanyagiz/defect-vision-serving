"""ONNX Runtime session management and NumPy/Pillow image preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image
import yaml

logger = logging.getLogger(__name__)

DEFAULT_CLASSES: tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
    "non_steel",
)
DEFAULT_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


class UnsupportedBitDepthError(ValueError):
    """Raised for integer or float images with more than 8 bits per channel."""


@dataclass(frozen=True)
class InferenceResult:
    """Structured output returned by ONNXDefectClassifier.predict."""

    predicted_class: str
    confidence: float
    inference_time_ms: float
    probabilities: dict[str, float]
    top_k: list[tuple[str, float]]


def preprocess_image(
    image: Image.Image,
    image_size: int = 224,
    mean: tuple[float, float, float] | list[float] = DEFAULT_MEAN,
    std: tuple[float, float, float] | list[float] = DEFAULT_STD,
) -> np.ndarray:
    """Convert a PIL image to a normalized NCHW float32 tensor suitable for ONNX Runtime."""
    # Pillow clips these modes to 0-255 instead of scaling them, which turns most of a 12- or
    # 16-bit image white. The real value range is not recorded in the file (12-bit data is
    # usually stored in 16 bits), so guessing a scale would be silently wrong as well.
    if image.mode.startswith("I") or image.mode == "F":
        raise UnsupportedBitDepthError(
            f"Images with more than 8 bits per channel are not supported (mode {image.mode}). "
            "Scale the sensor range to 8 bits before uploading."
        )
    rgb_image = image.convert("RGB")
    resized = rgb_image.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (arr - mean_arr) / std_arr

    chw = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax over the last dimension."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    return probs.astype(np.float32)


class ONNXDefectClassifier:
    """Thread-safe wrapper around an ONNX Runtime InferenceSession."""

    def __init__(
        self,
        model_path: str | Path,
        classes: list[str] | tuple[str, ...] = DEFAULT_CLASSES,
        image_size: int = 224,
        mean: tuple[float, float, float] | list[float] = DEFAULT_MEAN,
        std: tuple[float, float, float] | list[float] = DEFAULT_STD,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.classes = list(classes)
        self.image_size = int(image_size)
        self.mean = (float(mean[0]), float(mean[1]), float(mean[2]))
        self.std = (float(std[0]), float(std[1]), float(std[2]))
        self.requested_providers = providers or ["CPUExecutionProvider"]

        self._session: ort.InferenceSession | None = None
        self._input_name: str | None = None
        self._output_name: str | None = None

        if self.model_path.exists():
            self.load()
        else:
            logger.warning("ONNX model not found at %s; session not initialized.", self.model_path)

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def active_providers(self) -> list[str]:
        if self._session is None:
            return []
        return list(self._session.get_providers())

    def load(self) -> None:
        """Initialize the ONNX Runtime session with full graph optimizations."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model file not found: {self.model_path}")

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        intra_threads = os.getenv("ORT_INTRA_OP_NUM_THREADS")
        if intra_threads and intra_threads.isdigit():
            options.intra_op_num_threads = int(intra_threads)

        available = set(ort.get_available_providers())
        providers = [p for p in self.requested_providers if p in available] or ["CPUExecutionProvider"]

        session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=providers,
        )
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        # Probe once so a model that cannot serve this config is rejected at load time
        # instead of failing on every request. This also warms up the session.
        probe = np.zeros((1, 3, self.image_size, self.image_size), dtype=np.float32)
        output_shape = np.shape(session.run([output_name], {input_name: probe})[0])
        if output_shape != (1, len(self.classes)):
            raise ValueError(
                f"Model output shape {output_shape} does not match "
                f"configured class count ({len(self.classes)})."
            )

        self._session = session
        self._input_name = input_name
        self._output_name = output_name
        logger.info(
            "Loaded ONNX model %s with providers=%s (input=%s, output=%s)",
            self.model_path,
            self.active_providers,
            self._input_name,
            self._output_name,
        )

    def predict_tensor(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run raw ONNX Runtime inference on an NCHW float32 tensor and return logits."""
        if self._session is None or self._input_name is None or self._output_name is None:
            raise RuntimeError("ONNX Runtime session is not loaded.")
        outputs = self._session.run([self._output_name], {self._input_name: input_tensor})
        return np.asarray(outputs[0], dtype=np.float32)

    def predict(self, image: Image.Image, top_k: int = 3) -> InferenceResult:
        """Preprocess an image, run ONNX inference, and return structured predictions."""
        tensor = preprocess_image(
            image=image,
            image_size=self.image_size,
            mean=self.mean,
            std=self.std,
        )

        start = time.perf_counter()
        logits = self.predict_tensor(tensor)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        probs = softmax(logits)[0]
        prob_map = {cls_name: float(probs[idx]) for idx, cls_name in enumerate(self.classes)}
        sorted_items = sorted(prob_map.items(), key=lambda item: item[1], reverse=True)
        best_class, best_prob = sorted_items[0]
        k = max(1, min(top_k, len(sorted_items)))

        return InferenceResult(
            predicted_class=best_class,
            confidence=best_prob,
            inference_time_ms=elapsed_ms,
            probabilities=prob_map,
            top_k=sorted_items[:k],
        )

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "configs/config.yaml",
        model_path_override: str | Path | None = None,
    ) -> ONNXDefectClassifier:
        """Create an ONNXDefectClassifier from YAML config and optional environment overrides."""
        cfg: dict[str, Any] = {}
        path = Path(config_path)
        if path.exists():
            with path.open("r", encoding="utf-8") as fp:
                loaded = yaml.safe_load(fp)
                if isinstance(loaded, dict):
                    cfg = loaded

        model_cfg = cfg.get("model", {})
        serving_cfg = cfg.get("serving", {})

        primary = Path(model_path_override or serving_cfg.get("model_path", "models/model_int8.onnx"))
        fallback = Path(serving_cfg.get("fallback_model_path", "models/model_fp32.onnx"))
        chosen_path = primary if primary.exists() else (fallback if fallback.exists() else primary)

        return cls(
            model_path=chosen_path,
            classes=cfg.get("classes", list(DEFAULT_CLASSES)),
            image_size=int(model_cfg.get("image_size", 224)),
            mean=model_cfg.get("mean", list(DEFAULT_MEAN)),
            std=model_cfg.get("std", list(DEFAULT_STD)),
            providers=serving_cfg.get("providers", ["CPUExecutionProvider"]),
        )
