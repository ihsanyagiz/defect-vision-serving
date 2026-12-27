"""Resource limits protecting the inference API from oversized or excessive requests."""

from __future__ import annotations

from dataclasses import dataclass
import os

from fastapi import HTTPException, status
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def env_int(name: str, default: int, minimum: int = 1) -> int:
    """Read an integer environment variable, failing fast on invalid values."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class ServingLimits:
    """Limits applied to POST /predict, overridable through environment variables."""

    max_request_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    max_concurrent_predictions: int = 2
    max_queued_predictions: int = 32

    @classmethod
    def from_env(cls) -> ServingLimits:
        return cls(
            max_request_bytes=env_int("MAX_REQUEST_BYTES", cls.max_request_bytes),
            max_image_pixels=env_int("MAX_IMAGE_PIXELS", cls.max_image_pixels),
            max_concurrent_predictions=env_int(
                "MAX_CONCURRENT_PREDICTIONS", cls.max_concurrent_predictions
            ),
            max_queued_predictions=env_int("MAX_QUEUED_PREDICTIONS", cls.max_queued_predictions),
        )


class RequestSizeLimitMiddleware:
    """Reject request bodies above ``max_bytes`` with HTTP 413 while they are streaming.

    ``Content-Length`` allows an early rejection, but it is absent for chunked uploads, so
    received bytes are counted as well.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        detail = f"Request body exceeds the limit of {self.max_bytes} bytes."
        content_length = Headers(scope=scope).get("content-length", "")
        if content_length.isdecimal() and int(content_length) > self.max_bytes:
            response = JSONResponse(
                {"detail": detail}, status_code=status.HTTP_413_CONTENT_TOO_LARGE
            )
            await response(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # Raised inside the route's body parsing, which turns it into a response.
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=detail
                    )
            return message

        await self.app(scope, limited_receive, send)
