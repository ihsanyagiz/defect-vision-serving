"""API key authentication and per-client rate limiting for POST /predict."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import hmac
import math
import os
import time

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.limits import env_int

API_KEY_HEADER = "X-API-Key"
PROTECTED_PATH = "/predict"
MIN_API_KEY_LENGTH = 16


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8", "surrogateescape")).digest()


@dataclass(frozen=True)
class AccessPolicy:
    """Who may call /predict and how often. Keys are kept only as SHA-256 digests."""

    key_digests: tuple[bytes, ...] = ()
    rate_per_minute: int = 300
    burst: int = 30

    @property
    def auth_required(self) -> bool:
        return bool(self.key_digests)

    @classmethod
    def from_env(cls) -> AccessPolicy:
        raw = os.getenv("API_KEYS", "")
        keys = [key.strip() for key in raw.split(",") if key.strip()]
        if raw.strip() and not keys:
            # e.g. API_KEYS="," must not silently disable authentication.
            raise ValueError("API_KEYS is set but contains no key")
        if any(len(key) < MIN_API_KEY_LENGTH for key in keys):
            raise ValueError(f"Every key in API_KEYS must have at least {MIN_API_KEY_LENGTH} characters")
        return cls(
            key_digests=tuple(_digest(key) for key in keys),
            rate_per_minute=env_int("RATE_LIMIT_PER_MINUTE", cls.rate_per_minute, minimum=0),
            burst=env_int("RATE_LIMIT_BURST", cls.burst),
        )

    def match(self, presented: str) -> bytes | None:
        """Return the digest of the matching key, comparing in constant time."""
        digest = _digest(presented)
        matched = None
        for known in self.key_digests:
            if hmac.compare_digest(known, digest):
                matched = known
        return matched


class TokenBucketLimiter:
    """In-memory token buckets, one per client.

    State belongs to this process: with several workers or replicas each one enforces the
    limit separately. Only used from the event loop, so no lock is needed.
    """

    def __init__(
        self,
        rate_per_minute: int,
        burst: int,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.rate = rate_per_minute / 60.0
        self.burst = burst
        self.max_clients = max_clients
        self._clock = clock
        # client -> (tokens, last update), least recently seen first
        self._buckets: dict[bytes | str, tuple[float, float]] = {}

    def acquire(self, client: bytes | str) -> float:
        """Take one token. Return 0 if allowed, else the seconds until the next token."""
        now = self._clock()
        tokens, updated = self._buckets.pop(client, (float(self.burst), now))
        tokens = min(float(self.burst), tokens + (now - updated) * self.rate)
        allowed = tokens >= 1.0
        self._buckets[client] = (tokens - 1.0 if allowed else tokens, now)
        if len(self._buckets) > self.max_clients:
            del self._buckets[next(iter(self._buckets))]
        return 0.0 if allowed else (1.0 - tokens) / self.rate


class AccessControlMiddleware:
    """Authenticate and rate-limit prediction requests before their body is read.

    A FastAPI dependency would only run after the upload has been received and parsed.
    """

    def __init__(self, app: ASGIApp, policy: AccessPolicy) -> None:
        self.app = app
        self.policy = policy
        self.limiter = (
            TokenBucketLimiter(policy.rate_per_minute, policy.burst)
            if policy.rate_per_minute
            else None
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # endswith also covers deployments below a root_path.
        if scope["type"] != "http" or not scope["path"].endswith(PROTECTED_PATH):
            await self.app(scope, receive, send)
            return

        client: bytes | str = scope["client"][0] if scope.get("client") else "unknown"
        if self.policy.auth_required:
            key = self.policy.match(Headers(scope=scope).get(API_KEY_HEADER, ""))
            if key is None:
                response = JSONResponse(
                    {"detail": f"Missing or invalid API key. Send it in the {API_KEY_HEADER} header."},
                    status_code=401,
                    headers={"WWW-Authenticate": "ApiKey"},
                )
                await response(scope, receive, send)
                return
            client = key

        wait = self.limiter.acquire(client) if self.limiter else 0.0
        if wait > 0:
            response = JSONResponse(
                {"detail": "Rate limit exceeded. Retry later."},
                status_code=429,
                headers={"Retry-After": str(math.ceil(wait))},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
