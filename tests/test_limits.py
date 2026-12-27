"""Tests for upload limits, load shedding, and readiness of the serving API."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
import zlib

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from app.inference import ONNXDefectClassifier
from app.limits import ServingLimits
from app.main import create_app
from tests.test_inference import build_dummy_onnx_model


def _image_bytes(fmt: str = "PNG", size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 140, 160)).save(buf, format=fmt)
    return buf.getvalue()


def _png_header_only(width: int, height: int) -> bytes:
    """PNG declaring huge dimensions with almost no pixel data."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\0"))
        + chunk(b"IEND", b"")
    )


def _post(client: TestClient, data: bytes, content_type: str = "image/png"):
    return client.post("/predict", files={"file": ("upload", data, content_type)})


ClientFactory = Callable[[], TestClient]


@pytest.fixture()
def make_client(tmp_path: Path) -> Iterator[ClientFactory]:
    """Build clients lazily so tests can set limit variables first."""
    model_path = build_dummy_onnx_model(tmp_path / "model.onnx")
    clients: list[TestClient] = []

    def factory() -> TestClient:
        client = TestClient(create_app(ONNXDefectClassifier(model_path)))
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


def test_rejects_body_over_limit_by_content_length(
    make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_REQUEST_BYTES", "5000")
    client = make_client()
    assert _post(client, _image_bytes()).status_code == 200
    assert _post(client, b"x" * 6000).status_code == 413


def test_rejected_uploads_are_counted_in_metrics() -> None:
    """Runs in a fresh process: HTTP metrics register once per process, on the first app used."""
    script = """
from fastapi.testclient import TestClient
from app.main import app

with TestClient(app) as client:
    client.post("/predict", files={"file": ("a.png", b"x" * 6000, "image/png")})
    print(client.get("/metrics").text)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "MAX_REQUEST_BYTES": "5000"},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert 'http_requests_total{handler="/predict",method="POST",status="413"} 1.0' in result.stdout


def test_rejects_chunked_body_over_limit(
    make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunked uploads carry no Content-Length, so streamed bytes must be counted."""
    monkeypatch.setenv("MAX_REQUEST_BYTES", "5000")

    def body() -> Iterator[bytes]:
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n'
        for _ in range(10):
            yield b"x" * 1000
        yield b"\r\n--b--\r\n"

    response = make_client().post(
        "/predict", content=body(), headers={"content-type": "multipart/form-data; boundary=b"}
    )
    assert "content-length" not in response.request.headers
    assert response.status_code == 413


@pytest.mark.parametrize(
    "side",
    [
        6000,  # 36 MP: over our limit, below Pillow's own warning threshold
        14000,  # 196 MP: Pillow raises DecompressionBombError
    ],
)
def test_rejects_too_many_pixels(make_client: ClientFactory, side: int) -> None:
    response = _post(make_client(), _png_header_only(side, side))
    assert response.status_code == 413
    assert "pixels" in response.json()["detail"]


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "BMP", "TIFF", "WEBP"])
def test_accepts_supported_formats(make_client: ClientFactory, fmt: str) -> None:
    assert _post(make_client(), _image_bytes(fmt)).status_code == 200


def test_rejects_unsupported_format_despite_allowed_content_type(
    make_client: ClientFactory,
) -> None:
    """The real format decides, not the client-supplied content type."""
    client = make_client()
    assert _post(client, _image_bytes("GIF")).status_code == 400
    psd_header = b"8BPS\x00\x01" + b"\0" * 6 + struct.pack(">HIIHH", 3, 8, 8, 8, 3) + b"\0" * 64
    assert _post(client, psd_header).status_code == 400


@pytest.mark.parametrize(
    ("fmt", "dtype"),
    [("PNG", "uint16"), ("TIFF", "uint16"), ("TIFF", ">u2"), ("TIFF", "int32"), ("TIFF", "float32")],
)
def test_rejects_high_bit_depth_instead_of_clipping(
    make_client: ClientFactory, fmt: str, dtype: str
) -> None:
    pixels = np.linspace(0, 4095, 64 * 64).reshape(64, 64).astype(dtype)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format=fmt)
    response = _post(make_client(), buf.getvalue())
    assert response.status_code == 415
    assert "8 bits" in response.json()["detail"]


def test_rejects_empty_file(make_client: ClientFactory) -> None:
    response = _post(make_client(), b"")
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


def test_busy_predictions_keep_api_responsive_and_shed_load(
    make_client: ClientFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_CONCURRENT_PREDICTIONS", "1")
    monkeypatch.setenv("MAX_QUEUED_PREDICTIONS", "1")
    client = make_client()

    started = threading.Event()
    release = threading.Event()
    original = ONNXDefectClassifier.predict

    def blocking_predict(self: ONNXDefectClassifier, image: Image.Image, top_k: int = 3):
        started.set()
        assert release.wait(timeout=20)
        return original(self, image, top_k=top_k)

    monkeypatch.setattr(ONNXDefectClassifier, "predict", blocking_predict)
    limiter = client.app.state.predict_limiter

    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            running = pool.submit(_post, client, _image_bytes())
            assert started.wait(timeout=10)
            # The event loop must still answer while a prediction is in progress.
            assert pool.submit(client.get, "/livez").result(timeout=5).status_code == 200

            queued = pool.submit(_post, client, _image_bytes())
            for _ in range(500):
                if limiter.statistics().tasks_waiting == 1:
                    break
                time.sleep(0.01)
            assert limiter.statistics().tasks_waiting == 1

            rejected = pool.submit(_post, client, _image_bytes()).result(timeout=5)
            assert rejected.status_code == 503
            assert rejected.headers["retry-after"] == "1"
        finally:
            release.set()
        assert running.result(timeout=10).status_code == 200
        assert queued.result(timeout=10).status_code == 200


def test_probes_with_loaded_model(make_client: ClientFactory) -> None:
    client = make_client()
    assert client.get("/livez").status_code == 200
    assert client.get("/readyz").status_code == 200


@pytest.mark.parametrize("problem", ["missing", "corrupted", "wrong_class_count"])
def test_unusable_model_is_live_but_not_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    model_path = tmp_path / "model.onnx"
    if problem == "corrupted":
        model_path.write_bytes(b"not a model")
    elif problem == "wrong_class_count":
        build_dummy_onnx_model(model_path, num_classes=6)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(f"serving:\n  fallback_model_path: {(tmp_path / 'none.onnx').as_posix()}\n")
    monkeypatch.setenv("CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(create_app()) as client:
        assert client.get("/livez").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert client.get("/health").json()["status"] == "degraded"
        assert _post(client, _image_bytes()).status_code == 503


def test_classifier_rejects_class_count_mismatch(tmp_path: Path) -> None:
    model_path = build_dummy_onnx_model(tmp_path / "model.onnx", num_classes=6)
    with pytest.raises(ValueError, match="class count"):
        ONNXDefectClassifier(model_path)


@pytest.mark.parametrize("value", ["abc", "0", "-5"])
def test_invalid_limit_fails_fast(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("MAX_IMAGE_PIXELS", value)
    with pytest.raises(ValueError, match="MAX_IMAGE_PIXELS"):
        ServingLimits.from_env()
