"""``/internal/jobs/*``: the MCP server queues ``reenrich`` / ``reindex`` through the api."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("fastapi")

from podcast_scraper.db import engines  # noqa: E402
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.pipeline_job_registry import read_jobs  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.app]

TOKEN = "t0ken-for-tests"


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "ep1.gi.json").write_text(
        json.dumps({"grounded_insights": {"version": "1.0"}}), encoding="utf-8"
    )
    return tmp_path


def _client(corpus: Path, monkeypatch: pytest.MonkeyPatch, token: str = TOKEN) -> TestClient:
    monkeypatch.setenv("INTERNAL_JOBS_TOKEN", token)
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("path", ["/internal/jobs/enrichment", "/internal/jobs/reindex"])
def test_without_a_configured_token_the_seam_is_closed(
    corpus: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    r = _client(corpus, monkeypatch, token="").post(path, headers={"X-Internal-Token": "x"})
    assert r.status_code == 503
    assert read_jobs(corpus) == []


@pytest.mark.parametrize("headers", [{}, {"X-Internal-Token": "wrong"}])
def test_a_missing_or_wrong_token_is_refused_and_nothing_queued(
    corpus: Path, monkeypatch: pytest.MonkeyPatch, headers: dict
) -> None:
    r = _client(corpus, monkeypatch).post("/internal/jobs/reindex", headers=headers)
    assert r.status_code == 401
    assert read_jobs(corpus) == []


def test_a_forced_reenrich_is_queued_with_its_force(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (corpus / "viewer_operator.yaml").write_text("profile: airgapped_thin\n", encoding="utf-8")
    r = _client(corpus, monkeypatch).post(
        "/internal/jobs/enrichment", json={"force": True}, headers={"X-Internal-Token": TOKEN}
    )
    assert r.status_code == 202, r.text
    body = r.json()
    assert (body["status"], body["command_type"]) == ("queued", "corpus_enrichment")
    [job] = read_jobs(corpus)
    assert job["job_id"] == body["job_id"]
    assert "--force" in str(job["argv_summary"])


def test_a_reenrich_the_corpus_config_gives_nothing_to_run_is_refused(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same refusal as ``POST /api/jobs/enrichment``: no profile, no enrichers."""
    r = _client(corpus, monkeypatch).post(
        "/internal/jobs/enrichment", headers={"X-Internal-Token": TOKEN}
    )
    assert r.status_code == 400
    assert "No enrichers to run" in r.json()["detail"]
    assert read_jobs(corpus) == []


def test_a_rebuild_is_queued_as_a_reindex(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = _client(corpus, monkeypatch).post(
        "/internal/jobs/reindex", json={"rebuild": True}, headers={"X-Internal-Token": TOKEN}
    )
    assert r.status_code == 202, r.text
    body = r.json()
    assert (body["status"], body["command_type"]) == ("queued", "corpus_reindex")
    [job] = read_jobs(corpus)
    assert job["job_id"] == body["job_id"]
    assert "--rebuild" in str(job["argv_summary"])


def test_an_api_without_the_pipeline_database_answers_503(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(corpus, monkeypatch)
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    engines.reset_engines()
    r = client.post("/internal/jobs/reindex", headers={"X-Internal-Token": TOKEN})
    assert r.status_code == 503
    assert r.json()["detail"] == "The job store is not configured on this server."
