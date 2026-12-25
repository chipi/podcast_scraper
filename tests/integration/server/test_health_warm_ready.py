"""/api/health's ``warm_ready`` (operator 2026-12-25, readiness): what an extension that warms caches
says through ``app.state.warm_ready``, so a deploy keeps the old container serving until the new one
is warm. The status and the 200 stay what they were: clients read this body at start-up."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server.app import create_app  # noqa: E402

pytestmark = [pytest.mark.integration]


def test_no_warm_signal_is_none(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    if hasattr(app.state, "warm_ready"):
        del app.state.warm_ready
    got = TestClient(app).get("/api/health")
    assert got.status_code == 200 and got.json()["warm_ready"] is None


@pytest.mark.parametrize("ready", [False, True])
def test_the_warm_signal_is_served_and_changes_nothing_else(tmp_path: Path, ready: bool) -> None:
    app = create_app(tmp_path, static_dir=False)
    app.state.warm_ready = lambda: ready
    got = TestClient(app).get("/api/health")
    assert got.status_code == 200
    assert got.json()["warm_ready"] is ready
    assert got.json()["status"] in ("ok", "degraded")


def test_a_signal_that_raises_is_none_not_a_failed_health(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)

    def broken() -> bool:
        raise RuntimeError("the extension's state is gone")

    app.state.warm_ready = broken
    got = TestClient(app).get("/api/health")
    assert got.status_code == 200 and got.json()["warm_ready"] is None
