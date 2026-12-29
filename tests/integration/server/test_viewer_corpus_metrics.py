"""Integration tests for GET /api/corpus/stats, documents, and runs/summary (dashboard)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app
from tests._corpus_rows import publish_corpus, write_episode

pytestmark = [pytest.mark.integration]


@pytest.fixture
def corpus_engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A corpus engine of this test's own on the worker database: the routes open a connection
    before the stubbed intent runs, and without one they relied on an earlier test's engine."""
    from podcast_scraper.db import engines
    from podcast_scraper.db.settings import ENV_CORPUS_RO_URL
    from tests._database import worker_database_url

    url = worker_database_url()
    if url is None:
        pytest.skip("no test database URL")
    monkeypatch.setenv(ENV_CORPUS_RO_URL, url)
    engines.reset_engines()
    yield
    engines.reset_engines()


def _episode_doc(
    *,
    feed_id: str = "myfeed",
    episode_title: str = "Hello",
    episode_id: str = "ep1",
    published: str = "2024-03-10T00:00:00",
) -> dict:
    # episode_id parameterized (v2.6.1 #821): /api/corpus/stats now dedupes
    # by (feed_id, episode_id) — tests with multiple distinct episodes must
    # supply distinct ids, not rely on the default.
    return {
        "feed": {"feed_id": feed_id, "title": "My Show"},
        "episode": {
            "episode_id": episode_id,
            "title": episode_title,
            "published_date": published,
        },
        "summary": {"title": "Sum", "bullets": ["a"]},
    }


def test_corpus_stats_publish_month_histogram(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "a.metadata.json").write_text(
        json.dumps(_episode_doc(episode_id="ep_a", published="2024-01-05T00:00:00")),
        encoding="utf-8",
    )
    (meta / "b.metadata.json").write_text(
        json.dumps(
            _episode_doc(
                episode_id="ep_b",
                episode_title="B",
                published="2024-01-20T00:00:00",
            ),
        ),
        encoding="utf-8",
    )
    (meta / "c.metadata.json").write_text(
        json.dumps(
            _episode_doc(
                episode_id="ep_c",
                episode_title="C",
                published="2024-02-01T00:00:00",
                feed_id="otherfeed",
            ),
        ),
        encoding="utf-8",
    )

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/stats", params={"path": str(tmp_path)})
    assert r.status_code == 200
    body = r.json()
    assert body["path"] == str(tmp_path.resolve())
    hist = body["publish_month_histogram"]
    assert hist.get("2024-01") == 2
    assert hist.get("2024-02") == 1
    assert body["catalog_episode_count"] == 3
    assert body["catalog_feed_count"] == 2
    assert body["digest_topics_configured"] >= 2


def test_corpus_manifest_and_run_summary_documents(tmp_path: Path) -> None:
    manifest = {
        "schema_version": "1.0.0",
        "feeds": [{"stable_feed_dir": "f1", "episodes_processed": 3}],
    }
    (tmp_path / "corpus_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    summary = {"schema_version": "1.0.0", "overall_ok": True, "feeds": []}
    (tmp_path / "corpus_run_summary.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )

    publish_corpus(tmp_path)
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    m = client.get("/api/corpus/documents/manifest", params={"path": str(tmp_path)})
    assert m.status_code == 200
    assert m.json()["feeds"][0]["stable_feed_dir"] == "f1"

    s = client.get("/api/corpus/documents/run-summary", params={"path": str(tmp_path)})
    assert s.status_code == 200
    assert s.json()["overall_ok"] is True

    empty = tmp_path / "empty_sub"
    empty.mkdir()
    # A corpus without a manifest is a normal state (single-feed runs), not an error: a 404 here
    # put a console error on every Dashboard visit (public-only walk, 2026-11-17).
    publish_corpus(empty)
    miss = client.get("/api/corpus/documents/manifest", params={"path": str(empty)})
    assert miss.status_code == 200
    assert miss.json() is None


def test_corpus_runs_summary_discovers_run_json(tmp_path: Path) -> None:
    run_dir = tmp_path / "feeds" / "pod" / "run_2024"
    run_dir.mkdir(parents=True)
    run_payload = {
        "schema_version": "1.0.0",
        "run_id": "rid-1",
        "created_at": "2024-06-01T12:00:00Z",
        "metrics": {
            "run_duration_seconds": 120.5,
            "episodes_scraped_total": 5,
            "errors_total": 0,
            "gi_artifacts_generated": 5,
            "kg_artifacts_generated": 5,
            "time_scraping": 10.0,
            "time_parsing": 2.0,
            "time_normalizing": 1.0,
            "time_io_and_waiting": 30.0,
            "episode_statuses": [
                {"status": "ok"},
                {"status": "ok"},
                {"status": "failed"},
            ],
        },
    }
    (run_dir / "run.json").write_text(json.dumps(run_payload), encoding="utf-8")
    # A run belongs to the source its episodes name: the rows hold no run of a feed with none.
    write_episode(tmp_path, "feeds/pod/run_2024/metadata/e1", feed_id="pod", episode_id="e1")

    publish_corpus(tmp_path)
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/runs/summary", params={"path": str(tmp_path)})
    assert r.status_code == 200
    body = r.json()
    assert len(body["runs"]) == 1
    row = body["runs"][0]
    assert row["run_id"] == "rid-1"
    assert row["run_duration_seconds"] == 120.5
    assert row["episode_outcomes"]["ok"] == 2
    assert row["episode_outcomes"]["failed"] == 1
    assert "run_2024" in row["relative_path"]  # the run's natural id; the rows hold no path
    # #1269 / UXS-006 §6.5: feed_id inferred from ``feeds/<dir>/run_*/run.json``.
    assert row["feed_id"] == "pod"


def test_corpus_runs_summary_feed_id_per_feed_directory(tmp_path: Path) -> None:
    """#1269 — one run.json per (feed, timestamp); feed_id resolves per file."""

    def write(feed_dir: str, run_dir_name: str, run_id: str, ok: int, failed: int) -> None:
        d = tmp_path / "feeds" / feed_dir / run_dir_name
        d.mkdir(parents=True)
        payload = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "created_at": "2024-06-01T12:00:00Z",
            "metrics": {
                "run_duration_seconds": 1.0,
                "episodes_scraped_total": ok + failed,
                "episode_statuses": [{"status": "ok"}] * ok + [{"status": "failed"}] * failed,
            },
        }
        (d / "run.json").write_text(json.dumps(payload), encoding="utf-8")
        write_episode(
            tmp_path,
            f"feeds/{feed_dir}/{run_dir_name}/metadata/e_{run_id}",
            feed_id=feed_dir,
            episode_id=f"e_{run_id}",
        )

    write("rss_alpha_hash", "run_20240601", "r-a1", ok=3, failed=0)
    write("rss_beta_hash", "run_20240601", "r-b1", ok=2, failed=1)
    write("rss_alpha_hash", "run_20240602", "r-a2", ok=4, failed=0)

    publish_corpus(tmp_path)
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/runs/summary", params={"path": str(tmp_path)})
    assert r.status_code == 200
    body = r.json()
    feed_ids = sorted({row["feed_id"] for row in body["runs"]})
    assert feed_ids == ["rss_alpha_hash", "rss_beta_hash"]
    per_feed = {(row["feed_id"], row["run_id"]) for row in body["runs"]}
    assert per_feed == {
        ("rss_alpha_hash", "r-a1"),
        ("rss_alpha_hash", "r-a2"),
        ("rss_beta_hash", "r-b1"),
    }


def test_corpus_runs_summary_feed_id_absent_for_legacy_flat_layout(tmp_path: Path) -> None:
    """Legacy run.json placed directly under the corpus root (no feeds/ prefix)
    yields ``feed_id=None`` — schema stays compat with pre-#1269 corpora."""
    run_dir = tmp_path / "run_legacy_flat"
    run_dir.mkdir()
    payload = {
        "schema_version": "1.0.0",
        "run_id": "flat-1",
        "created_at": "2024-01-01T00:00:00Z",
        "metrics": {"run_duration_seconds": 1.0, "episode_statuses": [{"status": "ok"}]},
    }
    (run_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")

    publish_corpus(tmp_path)
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/runs/summary", params={"path": str(tmp_path)})
    assert r.status_code == 200
    assert r.json()["runs"][0]["feed_id"] is None


def test_corpus_runs_summary_legacy_string_episode_statuses(tmp_path: Path) -> None:
    """Older run.json used default=str for dataclass episode rows — parse status from repr."""
    run_dir = tmp_path / "feeds" / "legacy" / "run_legacy"
    run_dir.mkdir(parents=True)
    write_episode(
        tmp_path, "feeds/legacy/run_legacy/metadata/e1", feed_id="legacy", episode_id="e1"
    )
    ok_row = (
        "EpisodeStatus(episode_id='e1', episode_number=1, status='ok', "
        "error_type=None, error_message=None, stage=None, retry_count=0)"
    )
    fail_row = ok_row.replace("'ok'", "'failed'")
    run_payload = {
        "schema_version": "1.0.0",
        "run_id": "legacy",
        "created_at": "2024-01-01T00:00:00Z",
        "metrics": {
            "run_duration_seconds": 1.0,
            "episode_statuses": [ok_row, fail_row],
        },
    }
    (run_dir / "run.json").write_text(json.dumps(run_payload), encoding="utf-8")

    publish_corpus(tmp_path)
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/runs/summary", params={"path": str(tmp_path)})
    assert r.status_code == 200
    row = r.json()["runs"][0]
    assert row["episode_outcomes"]["ok"] == 1
    assert row["episode_outcomes"]["failed"] == 1


def test_served_from_rows_the_run_summary_document_is_its_corpus_meta_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corpus_engine: None
) -> None:
    """The import keeps ``corpus_run_summary.json`` as the ``corpus_run_summary`` row (#2709);
    served from rows the route returns it with no corpus directory, and answers as the file
    route does when the row is missing (404) or not an object (500)."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS

    missing = tmp_path / "no-corpus-here"
    stored: dict = {}
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(
        intents,
        "corpus_meta_values",
        lambda _conn, keys: {
            k: {"value": stored[k], "updated_at": None} for k in keys if k in stored
        },
    )
    client = TestClient(create_app(missing, static_dir=False), raise_server_exceptions=False)
    url = "/api/corpus/documents/run-summary"

    assert client.get(url, params={"path": str(missing)}).status_code == 404
    stored["corpus_run_summary"] = {"schema_version": "1.0.0", "overall_ok": True, "feeds": []}
    ok = client.get(url, params={"path": str(missing)})
    assert ok.status_code == 200, ok.text
    assert ok.json() == stored["corpus_run_summary"]
    stored["corpus_run_summary"] = ["not", "an", "object"]
    assert client.get(url, params={"path": str(missing)}).status_code == 500
    assert not missing.exists()


def test_served_from_rows_the_manifest_document_is_its_corpus_meta_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corpus_engine: None
) -> None:
    """As the run summary, but a corpus with no manifest is a normal state: ``null``, not 404."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS

    missing = tmp_path / "no-corpus-here"
    stored: dict = {}
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(
        intents,
        "corpus_meta_values",
        lambda _conn, keys: {
            k: {"value": stored[k], "updated_at": None} for k in keys if k in stored
        },
    )
    client = TestClient(create_app(missing, static_dir=False), raise_server_exceptions=False)
    url = "/api/corpus/documents/manifest"

    none = client.get(url, params={"path": str(missing)})
    assert (none.status_code, none.json()) == (200, None)
    stored["corpus_manifest"] = {"schema_version": "1.0.0", "feeds": [{"stable_feed_dir": "f1"}]}
    ok = client.get(url, params={"path": str(missing)})
    assert (ok.status_code, ok.json()) == (200, stored["corpus_manifest"])
    stored["corpus_manifest"] = "not an object"
    assert client.get(url, params={"path": str(missing)}).status_code == 500
    assert not missing.exists()
