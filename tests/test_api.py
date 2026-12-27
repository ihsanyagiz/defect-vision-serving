"""Integration tests for FastAPI /health, /predict, and /metrics endpoints."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.inference import DEFAULT_CLASSES, ONNXDefectClassifier
from app.main import create_app
from tests.test_inference import build_dummy_onnx_model


def _make_png_bytes(width: int = 200, height: int = 200) -> bytes:
    img = Image.new("RGB", (width, height), color=(120, 140, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Create a FastAPI TestClient backed by a real temporary ONNX Runtime session."""
    model_path = build_dummy_onnx_model(
        tmp_path / "test_model.onnx", num_classes=len(DEFAULT_CLASSES), image_size=224
    )
    classifier = ONNXDefectClassifier(model_path=model_path, classes=list(DEFAULT_CLASSES), image_size=224)
    application = create_app(classifier=classifier)
    with TestClient(application) as test_client:
        yield test_client


def test_dashboard_served_at_root(client: TestClient) -> None:
    """GET / serves the self-contained HTML QA dashboard."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Inspect Surface" in response.text
    assert "/predict?top_k=7" in response.text


def test_health_endpoint_healthy(client: TestClient) -> None:
    """GET /health returns healthy status and loaded model metadata."""
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert len(body["classes"]) == len(DEFAULT_CLASSES)
    assert "CPUExecutionProvider" in body["runtime_providers"]


def test_health_and_predict_when_model_missing(tmp_path: Path) -> None:
    """API degrades gracefully when the ONNX model file is absent."""
    missing_clf = ONNXDefectClassifier(model_path=tmp_path / "missing.onnx")
    application = create_app(classifier=missing_clf)

    with TestClient(application) as degraded_client:
        health_resp = degraded_client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "degraded"
        assert health_resp.json()["model_loaded"] is False

        pred_resp = degraded_client.post(
            "/predict",
            files={"file": ("sample.png", _make_png_bytes(), "image/png")},
        )
        assert pred_resp.status_code == 503


def test_predict_endpoint_success(client: TestClient) -> None:
    """POST /predict classifies a valid image and returns calibrated probabilities."""
    response = client.post(
        "/predict?top_k=3",
        files={"file": ("steel_defect.png", _make_png_bytes(), "image/png")},
    )
    assert response.status_code == 200

    body = response.json()
    assert body["predicted_class"] in DEFAULT_CLASSES
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["inference_time_ms"] >= 0.0
    assert len(body["probabilities"]) == len(DEFAULT_CLASSES)
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4
    assert len(body["top_k"]) == 3


def test_predict_rejects_invalid_media_type(client: TestClient) -> None:
    """POST /predict rejects non-image content types with HTTP 415."""
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 415


def test_predict_rejects_corrupted_image(client: TestClient) -> None:
    """POST /predict rejects unreadable image bytes with HTTP 400."""
    response = client.post(
        "/predict",
        files={"file": ("broken.png", b"corrupted-bytes", "image/png")},
    )
    assert response.status_code == 400


def test_metrics_endpoint_exposes_prometheus_metrics(client: TestClient) -> None:
    """GET /metrics exposes FastAPI HTTP metrics and custom prediction counters."""
    client.post(
        "/predict",
        files={"file": ("sample.png", _make_png_bytes(), "image/png")},
    )
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "defect_predictions_total" in response.text
    assert "defect_inference_duration_seconds" in response.text
    assert "defect_prediction_confidence_bucket" in response.text
    assert "defect_model_ready 1.0" in response.text
