"""The job store's two refusals reach a client as 503s, not as uncaught 500s.

``JobStoreNotConfigured`` (no ``pipeline_rw`` URL) and ``JobRegistryBusy`` (the registry held
past ``LOCK_TIMEOUT_S``) are states of the deployment, not request or app errors, the way a storage
``PermissionError`` is (``app._install_exception_handlers``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("fastapi")

from podcast_scraper.db import engines  # noqa: E402
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL  # noqa: E402
from podcast_scraper.server import pipeline_job_registry as registry  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402

pytestmark = [pytest.mark.integration]


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "ep1.gi.json").write_text(
        json.dumps({"grounded_insights": {"version": "1.0"}}), encoding="utf-8"
    )
    app = create_app(tmp_path, static_dir=False, enable_jobs_api=True)
    return TestClient(app, raise_server_exceptions=False)


def test_without_a_pipeline_database_the_jobs_api_answers_503_without_naming_the_setting(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    engines.reset_engines()
    r = client.get("/api/jobs")
    assert r.status_code == 503
    assert r.json()["detail"] == "The job store is not configured on this server."
    assert ENV_PIPELINE_RW_URL not in r.text


def test_a_registry_held_past_its_timeout_answers_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(registry, "LOCK_TIMEOUT_S", 0.1)
    with registry._PROCESS_LOCK:
        r = client.get("/api/jobs")
    assert r.status_code == 503
    assert r.headers.get("retry-after")
