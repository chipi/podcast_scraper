"""Integration tests for FastAPI app factory.

Requires ``fastapi`` (``pip install -e '.[dev]'``).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("fastapi")

from podcast_scraper.server.app import create_app, create_app_for_uvicorn
from tests._corpus_rows import write_episode

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]


def test_create_app_output_dir_none() -> None:
    app = create_app(None, static_dir=False)
    assert app.state.output_dir is None


def test_create_app_resolves_output_dir(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    assert app.state.output_dir == tmp_path.resolve()


def test_api_health_ok_with_metrics_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression guard (#1029): /api/health must stay 200 with metrics ON.

    The prod overlay sets ``PODCAST_METRICS_ENABLED=1``, which installs the
    Prometheus instrumentator middleware. fastapi 0.137's internal
    ``_IncludedRouter`` route type broke prometheus-fastapi-instrumentator
    8.0.0's route-name resolution (``'_IncludedRouter' object has no attribute
    'path'``) -> every request, including /api/health, 500'd, so the api never
    became healthy and prod/DR-drill deploys were blocked. stack-test runs the
    api metrics-OFF, so it never exercised this path; this test does. It runs
    against the installed fastapi, so a future incompatible bump fails here at
    PR time rather than at deploy time.
    """
    from prometheus_client import REGISTRY

    monkeypatch.setenv("PODCAST_METRICS_ENABLED", "1")
    # The instrumentator registers its collectors in the process-global default
    # registry; unregister whatever this app adds so the test is safe to re-run
    # and never collides with another metrics-on test ("Duplicated timeseries").
    before = set(REGISTRY._collector_to_names)
    try:
        client = TestClient(create_app(tmp_path, static_dir=False))
        assert client.get("/api/health").status_code == 200
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        # Per-route latency reaches past 1 s (prod routes run 2-12 s).
        route_buckets = [
            line
            for line in metrics.text.splitlines()
            if line.startswith("http_request_duration_seconds_bucket{")
            and 'handler="/api/health"' in line
        ]
        assert any('le="10.0"' in line for line in route_buckets), route_buckets
        assert any('le="60.0"' in line for line in route_buckets), route_buckets
    finally:
        for collector in set(REGISTRY._collector_to_names) - before:
            REGISTRY.unregister(collector)


def test_metrics_missing_package_does_not_crash_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ADR-120: telemetry must never break the app. With PODCAST_METRICS_ENABLED=1
    but the instrumentator package unavailable, create_app must SKIP metrics and
    still build + serve — it used to fail-loud with a RuntimeError.
    """
    import sys

    monkeypatch.setenv("PODCAST_METRICS_ENABLED", "1")
    # Setting the module to None in sys.modules makes
    # ``from prometheus_fastapi_instrumentator import Instrumentator`` raise
    # ImportError — the missing-package path.
    monkeypatch.setitem(sys.modules, "prometheus_fastapi_instrumentator", None)
    # Must NOT raise (was RuntimeError); the app builds + serves without metrics.
    client = TestClient(create_app(tmp_path, static_dir=False))
    assert client.get("/api/health").status_code == 200


def test_create_app_static_false_skips_mount() -> None:
    app = create_app(None, static_dir=False)
    names = [getattr(r, "name", None) for r in app.routes]
    assert "viewer" not in names


def test_create_app_enable_platform_noop() -> None:
    app = create_app(None, static_dir=False, enable_platform=True)
    assert app is not None
    assert getattr(app.state, "enable_platform", None) is True


def test_create_app_for_uvicorn_requires_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PODCAST_SERVE_OUTPUT_DIR", raising=False)
    with pytest.raises(RuntimeError, match="PODCAST_SERVE_OUTPUT_DIR"):
        create_app_for_uvicorn()


def test_create_app_for_uvicorn_uses_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PODCAST_SERVE_OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("PODCAST_SERVE_ENABLE_FEEDS_API", raising=False)
    monkeypatch.delenv("PODCAST_SERVE_ENABLE_OPERATOR_CONFIG_API", raising=False)
    app = create_app_for_uvicorn()
    assert app.state.output_dir == tmp_path.resolve()


def test_create_app_enable_feeds_without_output_dir_raises() -> None:
    with pytest.raises(ValueError, match="enable_feeds_api"):
        create_app(None, static_dir=False, enable_feeds_api=True)


def test_create_app_enable_operator_config_without_output_dir_raises() -> None:
    with pytest.raises(ValueError, match="enable_operator_config_api"):
        create_app(None, static_dir=False, enable_operator_config_api=True)


def test_create_app_enable_jobs_without_output_dir_raises() -> None:
    with pytest.raises(ValueError, match="enable_jobs_api"):
        create_app(None, static_dir=False, enable_jobs_api=True)


def test_create_app_wires_docker_jobs_factory_when_pipeline_exec_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PODCAST_PIPELINE_EXEC_MODE", "docker")
    app = create_app(tmp_path, static_dir=False, enable_jobs_api=True)
    factory = getattr(app.state, "jobs_subprocess_factory", None)
    assert callable(factory)
    assert asyncio.iscoroutinefunction(factory)


def test_create_app_wires_docker_jobs_factory_when_pipeline_exec_mode_mixed_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PODCAST_PIPELINE_EXEC_MODE", "Docker")
    app = create_app(tmp_path, static_dir=False, enable_jobs_api=True)
    factory = getattr(app.state, "jobs_subprocess_factory", None)
    assert callable(factory)
    assert asyncio.iscoroutinefunction(factory)


def test_create_app_static_dir_none_resolves_default_dist(tmp_path: Path) -> None:
    """``static_dir=None`` uses ``_default_static_dir()`` like ``True``."""
    with patch("podcast_scraper.server.app._default_static_dir", return_value=tmp_path):
        app = create_app(None, static_dir=None)
    names = [getattr(r, "name", None) for r in app.routes]
    assert "viewer" in names


def test_create_app_jobs_pins_operator_config_file_argument(tmp_path: Path) -> None:
    op = tmp_path / "shared.yaml"
    op.write_text("k: v\n", encoding="utf-8")
    app = create_app(
        tmp_path,
        static_dir=False,
        enable_jobs_api=True,
        operator_config_file=str(op),
    )
    assert app.state.operator_config_fixed_path == op.resolve()


def test_create_app_jobs_reads_operator_config_from_serve_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    op = tmp_path / "from_env.yaml"
    op.write_text("k: v\n", encoding="utf-8")
    monkeypatch.setenv("PODCAST_SERVE_CONFIG_FILE", str(op))
    app = create_app(tmp_path, static_dir=False, enable_jobs_api=True)
    assert app.state.operator_config_fixed_path == op.resolve()


def test_create_app_for_uvicorn_reads_feed_flags_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PODCAST_SERVE_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("PODCAST_SERVE_ENABLE_FEEDS_API", "1")
    monkeypatch.setenv("PODCAST_SERVE_ENABLE_OPERATOR_CONFIG_API", "true")
    app = create_app_for_uvicorn()
    assert app.state.feeds_api_enabled is True
    assert app.state.operator_config_api_enabled is True


def test_create_app_custom_static_dir_not_dir(tmp_path: Path) -> None:
    ghost = tmp_path / "missing_dist"
    app = create_app(tmp_path, static_dir=ghost)
    names = [getattr(r, "name", None) for r in app.routes]
    assert "viewer" not in names


def test_create_app_true_static_uses_default_when_present(tmp_path: Path) -> None:
    with patch("podcast_scraper.server.app._default_static_dir", return_value=tmp_path):
        app = create_app(None, static_dir=True)
    names = [getattr(r, "name", None) for r in app.routes]
    assert "viewer" in names


def test_api_corpus_text_file_not_shadowed_by_static_mount(tmp_path: Path) -> None:
    """Regression: ``mount('/', StaticFiles)`` must not swallow ``/api/corpus/text-file``."""
    with patch("podcast_scraper.server.app._default_static_dir", return_value=tmp_path):
        app = create_app(tmp_path, static_dir=True)
    run = "feeds/f/run_1"
    write_episode(tmp_path, f"{run}/metadata/t", episode_id="e1")
    (tmp_path / run / "transcripts").mkdir(parents=True)
    (tmp_path / run / "transcripts" / "t.txt").write_text("hi", encoding="utf-8")
    client = TestClient(app)
    r = client.get("/api/corpus/text-file", params={"relpath": f"{run}/transcripts/t.txt"})
    assert r.status_code == 200
    assert r.text == "hi"


def test_api_health_and_search_no_corpus(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json().get("status") == "ok"
    s = client.get("/api/search?q=hello")
    assert s.status_code == 200
    body = s.json()
    assert body.get("query") == "hello"


def test_api_artifacts_lists_empty_corpus(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/artifacts", params={"path": str(tmp_path)})
    assert r.status_code == 200
    data = r.json()
    assert data.get("artifacts") == []
