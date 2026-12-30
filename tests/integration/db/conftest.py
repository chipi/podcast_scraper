"""The rows harness's tests build apps under ``TestClient`` and truncate the corpus between tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_cache_warm(monkeypatch: pytest.MonkeyPatch) -> None:
    """An installed extension's server-started hook warms caches in a thread that keeps reading
    the database after the test, and the harness's teardown TRUNCATE then waits on it. Player reads
    this switch; a public install has no warm, so it changes nothing there."""
    monkeypatch.setenv("APP_CACHE_WARMING", "0")
