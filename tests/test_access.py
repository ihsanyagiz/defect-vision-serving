"""Tests for API key authentication and rate limiting of POST /predict."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.access import AccessControlMiddleware, AccessPolicy, TokenBucketLimiter
from app.inference import ONNXDefectClassifier
from app.main import create_app
from tests.test_inference import build_dummy_onnx_model

KEY_A = "key-a-0123456789abcdef"
KEY_B = "key-b-0123456789abcdef"


@pytest.fixture()
def classifier(tmp_path: Path) -> ONNXDefectClassifier:
    return ONNXDefectClassifier(build_dummy_onnx_model(tmp_path / "model.onnx"))


@pytest.fixture()
def secured(
    classifier: ONNXDefectClassifier, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    """API with two keys, a burst of 2, and practically no refill during the test."""
    monkeypatch.setenv("API_KEYS", f"{KEY_A}, {KEY_B}")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    monkeypatch.setenv("RATE_LIMIT_BURST", "2")
    with TestClient(create_app(classifier)) as client:
        yield client


def _predict(client: TestClient, key: str | bytes | None = None):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (90, 90, 90)).save(buf, format="PNG")
    headers = {} if key is None else {"X-API-Key": key}
    return client.post(
        "/predict", files={"file": ("a.png", buf.getvalue(), "image/png")}, headers=headers
    )


@pytest.mark.parametrize(
    "key", [None, "", "wrong-key-0123456789", KEY_A[:-1], f"{KEY_A}, {KEY_B}", b"\xff\xfe-not-ascii"]
)
def test_missing_or_wrong_key_is_rejected(secured: TestClient, key: str | bytes | None) -> None:
    response = _predict(secured, key)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "ApiKey"


def test_every_configured_key_is_accepted(secured: TestClient) -> None:
    assert _predict(secured, KEY_A).status_code == 200
    assert _predict(secured, KEY_B).status_code == 200


def test_operational_endpoints_need_no_key(secured: TestClient) -> None:
    for path in ("/", "/health", "/livez", "/readyz", "/metrics"):
        assert secured.get(path).status_code == 200
    assert secured.get("/health").json()["auth_required"] is True


def test_rate_limit_is_per_key(secured: TestClient) -> None:
    assert [_predict(secured, KEY_A).status_code for _ in range(3)] == [200, 200, 429]
    assert 1 <= int(_predict(secured, KEY_A).headers["retry-after"]) <= 60
    assert _predict(secured, KEY_B).status_code == 200


def test_failed_logins_do_not_consume_a_clients_quota(secured: TestClient) -> None:
    for _ in range(5):
        assert _predict(secured, "wrong-key-0123456789").status_code == 401
    assert _predict(secured, KEY_A).status_code == 200


def test_without_keys_predict_is_open_but_rate_limited(
    classifier: ONNXDefectClassifier, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    monkeypatch.setenv("RATE_LIMIT_BURST", "1")
    with TestClient(create_app(classifier)) as client:
        assert client.get("/health").json()["auth_required"] is False
        assert [_predict(client).status_code for _ in range(2)] == [200, 429]


def test_zero_rate_disables_the_limit(
    classifier: ONNXDefectClassifier, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    monkeypatch.setenv("RATE_LIMIT_BURST", "1")
    with TestClient(create_app(classifier)) as client:
        assert {_predict(client).status_code for _ in range(5)} == {200}


def test_rejected_upload_is_never_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unauthenticated clients must not be able to make the server receive uploads."""
    monkeypatch.setenv("API_KEYS", KEY_A)
    sent: list[dict] = []

    async def app(scope, receive, send) -> None:
        raise AssertionError("request reached the application")

    async def receive() -> dict:
        raise AssertionError("request body was read")

    async def send(message: dict) -> None:
        sent.append(message)

    middleware = AccessControlMiddleware(app, AccessPolicy.from_env())
    for path in ("/predict", "/prefix/predict"):
        sent.clear()
        scope = {"type": "http", "path": path, "headers": [], "client": ("10.0.0.1", 1)}
        asyncio.run(middleware(scope, receive, send))
        assert sent[0]["status"] == 401


def test_openapi_documents_the_key_header(secured: TestClient) -> None:
    spec = secured.get("/openapi.json").json()
    assert spec["components"]["securitySchemes"]["APIKeyHeader"]["name"] == "X-API-Key"
    assert spec["paths"]["/predict"]["post"]["security"] == [{"APIKeyHeader": []}]


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("API_KEYS", "short", "at least 16"),
        ("API_KEYS", f"{KEY_A},short", "at least 16"),
        ("API_KEYS", " , ", "contains no key"),
        ("RATE_LIMIT_PER_MINUTE", "-1", "RATE_LIMIT_PER_MINUTE"),
        ("RATE_LIMIT_BURST", "0", "RATE_LIMIT_BURST"),
    ],
)
def test_invalid_configuration_fails_fast(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, message: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=message) as error:
        AccessPolicy.from_env()
    assert KEY_A not in str(error.value)


def test_token_bucket_refills_over_time_up_to_burst() -> None:
    now = 0.0
    limiter = TokenBucketLimiter(rate_per_minute=60, burst=2, clock=lambda: now)
    assert [limiter.acquire("c") for _ in range(3)] == [0.0, 0.0, 1.0]
    now = 0.5
    assert limiter.acquire("c") == pytest.approx(0.5)
    now = 1.0
    assert limiter.acquire("c") == 0.0
    now = 1000.0
    assert [limiter.acquire("c") > 0 for _ in range(3)] == [False, False, True]


def test_token_bucket_memory_is_bounded() -> None:
    limiter = TokenBucketLimiter(rate_per_minute=1, burst=1, max_clients=3, clock=lambda: 0.0)
    for i in range(10):
        limiter.acquire(f"client-{i}")
    assert len(limiter._buckets) == 3
    assert limiter.acquire("client-9") > 0
