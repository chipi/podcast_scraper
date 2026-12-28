"""GET /api/version waits for no worker thread (the load gate, lock b57b836: cold requests held all
40 of AnyIO's threads and /version, a sync route, queued behind them for up to 1.6 s): its snapshot
is held and rebuilt on its own thread, and a signed-in caller's user is read on version's own."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Iterator

import anyio
import pytest
from fastapi.testclient import TestClient

from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.server.routes import version as route
from tests.integration.server.test_version_route import _app, _build, _login  # noqa: F401

pytestmark = [pytest.mark.integration]


@pytest.fixture
def every_worker_held(tmp_path: Path) -> Iterator[tuple[TestClient, dict, dict]]:
    """A client on an app whose only worker thread is held by a request that waits until the test
    ends, with a listener's and an admin's session cookie: every call goes through this client, on
    its loop, as each ``TestClient`` outside ``with`` runs a loop (and a thread limiter) of its own.
    """
    release = threading.Event()
    with use_extensions([Extension(name="m", version_info=lambda: {"version": "1"})]):
        app = _app(tmp_path)

        @app.get("/test/hold")
        def hold() -> dict:
            release.wait(30)
            return {}

        with TestClient(app) as anon:
            listener = _session(_login(app, "listener"))
            admin = _session(_login(app, "boss"))
            anon.get("/api/version")  # the first read of the snapshot

            def one_worker() -> None:
                anyio.to_thread.current_default_thread_limiter().total_tokens = 1

            anon.portal.call(one_worker)  # type: ignore[union-attr]
            holder = threading.Thread(target=lambda: anon.get("/test/hold"), daemon=True)
            holder.start()
            time.sleep(0.3)
            try:
                yield anon, listener, admin
            finally:
                release.set()
                holder.join(10)


def _session(client: TestClient) -> dict:
    return {"Cookie": "; ".join(f"{k}={v}" for k, v in client.cookies.items())}


def _timed(client: TestClient, headers: dict | None = None) -> tuple[float, dict]:
    started = time.monotonic()
    body = client.get("/api/version", headers=headers or {}, timeout=5).json()
    return time.monotonic() - started, body


def test_version_answers_every_caller_while_every_worker_thread_is_held(
    every_worker_held: tuple[TestClient, dict, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, listener, admin = every_worker_held
    monkeypatch.setattr(route, "CACHE_SECONDS", 0.0)  # every call finds the snapshot stale
    for headers, admin_fields in ((None, False), (listener, False), (admin, True), (None, False)):
        took, body = _timed(client, headers)
        assert took < 1.0, took
        assert body["api"]["version"] == "9.9.9"
        assert ("modules" in body) is admin_fields


def test_a_slow_snapshot_rebuild_is_not_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once read, a stale snapshot is answered while its rebuild runs on its own thread."""
    slow = threading.Event()

    def database() -> dict:
        if slow.is_set():
            time.sleep(2.0)
        return {"configured": True, "schema_at_head": True}

    monkeypatch.setattr(route, "_database_snapshot", database)
    client = TestClient(_app(tmp_path))
    assert client.get("/api/version").status_code == 200
    monkeypatch.setattr(route, "CACHE_SECONDS", 0.0)
    slow.set()
    took, body = _timed(client)
    assert took < 1.0, took
    assert body["database"] == {"configured": True, "schema_at_head": True}


def test_a_hung_first_build_answers_without_its_extras_and_the_next_call_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eval's review V1: a first build that hangs (a database connect that never returns) would
    hang the first call and every rebuild after it."""
    hung = threading.Event()
    calls: list[int] = []

    def database() -> dict:
        calls.append(1)
        hung.wait(30)
        return {"configured": True, "schema_at_head": True}

    monkeypatch.setattr(route, "_database_snapshot", database)
    monkeypatch.setattr(route, "FIRST_BUILD_WAIT_S", 0.3)
    client = TestClient(_app(tmp_path))
    try:
        took, body = _timed(client)
        assert took < 2.0, took
        assert body["release"] == "b5a243d"
        assert body["database"]["schema_at_head"] is None
        assert body["corpus"] == {"code_version": None, "produced_by": None}
        took, _body = _timed(client)
        assert took < 2.0, took
        deadline = time.monotonic() + 2.0
        while len(calls) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(calls) == 2, "the second call did not start a new build"
    finally:
        hung.set()


def test_a_scrape_reads_the_held_snapshot_and_builds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eval's review V2: the collector rebuilt a stale snapshot inline on the scrape's worker
    thread."""
    slow = threading.Event()

    def database() -> dict:
        if slow.is_set():
            time.sleep(2.0)
        return {"configured": True, "schema_at_head": True}

    monkeypatch.setattr(route, "_database_snapshot", database)
    app = _app(tmp_path)
    TestClient(app).get("/api/version")
    monkeypatch.setattr(route, "_metrics_app", __import__("weakref").ref(app))
    monkeypatch.setattr(route, "CACHE_SECONDS", 0.0)
    slow.set()
    started = time.monotonic()
    families = list(route._VersionCollector().collect())
    assert time.monotonic() - started < 1.0
    assert any(s.labels.get("version") == "9.9.9" for f in families for s in f.samples)


def test_a_build_ended_by_a_base_exception_does_not_stop_the_rebuilds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public's review: a BaseException in the build thread left the rebuild marked in flight,
    so no later call started another and the snapshot stayed stale for the process's life."""

    class Stop(BaseException):
        pass

    calls: list[int] = []
    real = route._database_snapshot

    def database() -> dict:
        calls.append(1)
        if len(calls) == 2:
            raise Stop()
        return real()

    monkeypatch.setattr(route, "_database_snapshot", database)
    app = _app(tmp_path)
    client = TestClient(app)
    assert client.get("/api/version").status_code == 200
    monkeypatch.setattr(route, "CACHE_SECONDS", 0.0)
    for _ in range(3):
        client.get("/api/version")
        time.sleep(0.2)
    assert len(calls) >= 3, calls
