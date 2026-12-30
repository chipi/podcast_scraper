"""The ``database`` component on a real database (plan row 37): each degraded reason, the route's
body, and ``podcast_db_schema_info`` following the probe's read of ``alembic_version``."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import column, delete, insert, table, update

from podcast_scraper import health_contract as hc
from podcast_scraper.db import engines, health_probe, migrate
from podcast_scraper.db.schema import job_leases
from podcast_scraper.db.settings import CorpusSettings, ENV_CORPUS_RO_URL
from podcast_scraper.extensions import use_extensions
from podcast_scraper.server.app import create_app
from tests._database import worker_database_url

pytestmark = [pytest.mark.integration]


@pytest.fixture(autouse=True)
def corpus_engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    url = worker_database_url()
    assert url is not None
    monkeypatch.setenv(ENV_CORPUS_RO_URL, url)
    engines.init_corpus_engine(CorpusSettings(url=url))
    saved = (dict(hc._components), {k: list(v) for k, v in hc._capabilities.items()})
    yield
    hc._components.clear()
    hc._components.update(saved[0])
    hc._capabilities.clear()
    hc._capabilities.update(saved[1])


def _plane() -> str:
    settings = engines.current_settings()
    assert settings is not None
    return settings.plane


@contextmanager
def plane_revision(value: str) -> Iterator[None]:
    versions = table(migrate.KERNEL.version_table, column("version_num"), schema=_plane())
    with engines.rw_engine().begin() as conn:
        before = conn.execute(versions.select()).scalar_one()
        conn.execute(update(versions).values(version_num=value))
    try:
        yield
    finally:
        with engines.rw_engine().begin() as conn:
            conn.execute(update(versions).values(version_num=before))


def test_a_healthy_database_is_up_and_reads_the_plane_revision() -> None:
    reading = health_probe.check_database()
    assert reading.status == hc.UP, reading.reason
    assert reading.latency_ms is not None
    assert reading.detail["plane"] == _plane()
    assert reading.detail["current_revision"] == migrate.head_revision()
    assert reading.detail["schema_at_head"] is True


def test_a_slow_select_is_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(health_probe, "SLOW_MS", -1)
    reading = health_probe.check_database()
    assert reading.status == hc.DEGRADED
    assert "plane answered SELECT 1 in" in (reading.reason or "")
    assert "corpus answered SELECT 1 in" in (reading.reason or "")


def test_connections_near_the_limit_are_degraded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(health_probe, "CONNECTIONS_DEGRADED", 0.0)
    reading = health_probe.check_database()
    assert reading.status == hc.DEGRADED
    assert "connections in use" in (reading.reason or "")


def test_a_schema_behind_its_head_is_degraded() -> None:
    with plane_revision("not_the_head"):
        reading = health_probe.check_database()
    assert reading.status == hc.DEGRADED
    assert f"{_plane()} schema at not_the_head" in (reading.reason or "")
    assert reading.detail["schema_at_head"] is False


def test_a_corpus_exclusive_lease_names_its_holder() -> None:
    url = worker_database_url()
    assert url is not None
    from sqlalchemy import create_engine

    writer = create_engine(url)
    try:
        with writer.begin() as conn:
            conn.execute(
                insert(job_leases).values(
                    resource="corpus",
                    mode="exclusive",
                    holder="migration-0066",
                    expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
                )
            )
        reading = health_probe.check_database()
    finally:
        with writer.begin() as conn:
            conn.execute(delete(job_leases).where(job_leases.c.holder == "migration-0066"))
        writer.dispose()
    assert reading.status == hc.DEGRADED
    assert reading.reason == "corpus exclusive lease held by migration-0066"


def test_the_route_serves_the_contract_once_the_probe_has_read(tmp_path: Path) -> None:
    """Public's components: an installed extension registers its own, each up after its own probe."""
    with use_extensions([]), TestClient(create_app(tmp_path, static_dir=False)) as client:
        probe = hc.component("database")
        assert probe is not None
        probe.probe_once()
        got = client.get("/api/health/ready")
    assert got.status_code == 200
    body = got.json()
    assert body["contract"] == "flotilla.health/1"
    assert body["status"] == "up", body["components"]
    (database,) = [c for c in body["components"] if c["name"] == "database"]
    assert database["status"] == "up" and database["kind"] == "database"
    assert body["capabilities"]["search"] == {
        "ready": True,
        "needs": ["database"],
        "blocked_by": [],
    }
    assert body["capabilities"]["api"]["ready"] is True


def test_with_an_operator_key_the_route_takes_the_read_key_and_health_stays_open(
    tmp_path: Path,
) -> None:
    """H8: the contract names lease holders and revisions, so it is operator surface (the
    fleet reads it with the read key derived from the operator key); ``/api/health`` is not."""
    from podcast_scraper.server.app_operator_guard import derived_read_key

    app = create_app(tmp_path, static_dir=False)
    app.state.operator_api_key = "operator-secret"
    client = TestClient(app)
    assert client.get("/api/health/ready").status_code == 403
    assert client.get("/api/health").status_code == 200
    read = {"X-Operator-Key": derived_read_key("operator-secret")}
    got = client.get("/api/health/ready", headers=read)
    assert got.status_code == 200
    assert got.json()["contract"] == "flotilla.health/1"


def test_the_metrics_endpoint_carries_the_health_gauges() -> None:
    pytest.importorskip("prometheus_client")
    from prometheus_client import generate_latest

    assert hc.install_metrics() is True
    probe = health_probe.install_database_component()
    assert probe is not None
    probe.probe_once()
    text = generate_latest().decode()
    assert 'health_component_up{component="database",system="closelistening"} 1.0' in text
    assert 'health_capability_ready{capability="search",system="closelistening"} 1.0' in text


def test_with_no_database_an_earlier_database_component_is_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert health_probe.install_database_component() is not None
    monkeypatch.setattr(engines, "engines_open", lambda: False)
    monkeypatch.delenv(ENV_CORPUS_RO_URL)
    assert health_probe.install_database_component() is None
    assert hc.component("database") is None


def test_the_schema_metric_follows_a_changed_alembic_version_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("prometheus_client")
    from prometheus_client import generate_latest

    from podcast_scraper.server.routes import version as route

    monkeypatch.setattr(route, "CACHE_SECONDS", 0.0)
    app = create_app(tmp_path, static_dir=False)
    assert route.install_version_metrics(app) is True
    probe = health_probe.install_database_component()
    assert probe is not None
    probe.probe_once()
    head = migrate.head_revision()
    assert f'podcast_db_schema_info{{at_head="true",plane="{_plane()}",revision="{head}"}}' in (
        generate_latest().decode()
    )
    with plane_revision("moved_on"):
        probe.probe_once()
        text = generate_latest().decode()
    assert f'podcast_db_schema_info{{at_head="false",plane="{_plane()}",revision="moved_on"}}' in (
        text
    )
