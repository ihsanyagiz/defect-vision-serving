"""Shared test configuration."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clean_access_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep keys and limits from the developer's shell out of the tests."""
    for name in ("API_KEYS", "RATE_LIMIT_PER_MINUTE", "RATE_LIMIT_BURST"):
        monkeypatch.delenv(name, raising=False)
