"""Served from rows, the dashboard reads the ``corpus_manifest`` row, not the file: every write of
the manifest writes the row too, or the dashboard serves the cut-over's copy for good (database,
2026-12-13)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete, insert, select

from podcast_scraper.db import engines
from podcast_scraper.db.schema import corpus_meta
from podcast_scraper.db.settings import CorpusSettings, ENV_PIPELINE_RW_URL, ENV_SERVED_FROM_ROWS
from podcast_scraper.server.app import create_app
from podcast_scraper.utils import filesystem
from podcast_scraper.workflow.corpus_operations import (
    CORPUS_MANIFEST_FILE,
    CORPUS_RUN_SUMMARY_FILE,
    MultiFeedFeedResult,
    upsert_corpus_manifest_feed,
    utc_iso_now,
    write_corpus_manifest,
    write_corpus_run_summary,
)
from tests._database import worker_database_url

pytestmark = [pytest.mark.integration]

_A, _B, _C = (f"https://{h}.example/feed.xml" for h in ("a", "b", "c"))
_KEYS = ("corpus_manifest", "corpus_run_summary")


def _fr(url: str) -> MultiFeedFeedResult:
    return MultiFeedFeedResult(url, True, None, 1, finished_at=utc_iso_now())


@pytest.fixture
def served_from_rows(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    url = worker_database_url()
    if url is None:
        pytest.skip("set PODCAST_TEST_DATABASE_URL (make test-db-up)")
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    engines.init_corpus_engine(CorpusSettings(url=url))
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(delete(corpus_meta).where(corpus_meta.c.key.in_(_KEYS)))
    try:
        yield engine
    finally:
        with engine.begin() as conn:
            conn.execute(delete(corpus_meta).where(corpus_meta.c.key.in_(_KEYS)))
        engine.dispose()


def _row(engine: Any, key: str = "corpus_manifest") -> Any:
    with engine.connect() as conn:
        return conn.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == key)
        ).scalar_one_or_none()


def _two_feed_corpus_with_its_cut_over_row(tmp_path: Path, engine: Any) -> Path:
    parent = tmp_path / "corpus"
    for url in (_A, _B):
        (parent / "feeds" / filesystem.feed_workspace_dirname(url)).mkdir(parents=True)
    doc = {"feeds": [{"feed_url": _A}, {"feed_url": _B}], "updated_at": "2026-11-30T00:00:00Z"}
    (parent / CORPUS_MANIFEST_FILE).write_text(json.dumps(doc), encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(insert(corpus_meta).values(key="corpus_manifest", value=doc))
    return parent


def test_a_single_feed_stamp_writes_the_row_the_dashboard_serves(
    tmp_path: Path, served_from_rows: Any
) -> None:
    parent = _two_feed_corpus_with_its_cut_over_row(tmp_path, served_from_rows)

    upsert_corpus_manifest_feed(str(parent), _fr(_C))

    on_disk = json.loads((parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert sorted(f["feed_url"] for f in on_disk["feeds"]) == [_A, _B, _C]
    assert _row(served_from_rows) == on_disk
    client = TestClient(create_app(parent, static_dir=False))
    got = client.get("/api/corpus/documents/manifest")
    assert got.status_code == 200, got.text
    assert sorted(f["feed_url"] for f in got.json()["feeds"]) == [_A, _B, _C]


def test_the_batch_write_writes_the_row_too(tmp_path: Path, served_from_rows: Any) -> None:
    """``finalize_multi_feed_batch`` and the rollback route write through write_corpus_manifest."""
    parent = _two_feed_corpus_with_its_cut_over_row(tmp_path, served_from_rows)

    write_corpus_manifest(str(parent), [_fr(_A), _fr(_B), _fr(_C)])

    on_disk = json.loads((parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert _row(served_from_rows) == on_disk


def test_on_files_no_row_is_written(
    tmp_path: Path, served_from_rows: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before the cut-over the file is the manifest; a rehearsal's database URLs alone must not
    put a row the cut-over's import would then refuse as another value."""
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS)
    parent = tmp_path / "corpus"
    parent.mkdir()

    write_corpus_manifest(str(parent), [_fr(_A)])

    assert (parent / CORPUS_MANIFEST_FILE).is_file()
    assert _row(served_from_rows) is None


def test_a_run_summary_write_writes_the_row_the_dashboard_serves(
    tmp_path: Path, served_from_rows: Any
) -> None:
    """Served from rows, /corpus/documents/run-summary is the ``corpus_run_summary`` row."""
    parent = tmp_path / "corpus"
    parent.mkdir()
    with served_from_rows.begin() as conn:
        conn.execute(
            insert(corpus_meta).values(key="corpus_run_summary", value={"feeds": [], "old": True})
        )

    doc = write_corpus_run_summary(str(parent), [_fr(_A), _fr(_C)], overall_ok=True)

    on_disk = json.loads((parent / CORPUS_RUN_SUMMARY_FILE).read_text(encoding="utf-8"))
    assert on_disk == doc
    assert _row(served_from_rows, "corpus_run_summary") == on_disk
    client = TestClient(create_app(parent, static_dir=False))
    got = client.get("/api/corpus/documents/run-summary")
    assert got.status_code == 200, got.text
    assert [f["feed_url"] for f in got.json()["feeds"]] == [_A, _C]


def test_on_files_a_run_summary_writes_no_row(
    tmp_path: Path, served_from_rows: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS)
    parent = tmp_path / "corpus"
    parent.mkdir()

    write_corpus_run_summary(str(parent), [_fr(_A)], overall_ok=True)

    assert (parent / CORPUS_RUN_SUMMARY_FILE).is_file()
    assert _row(served_from_rows, "corpus_run_summary") is None


def test_a_rollback_rewrites_the_manifest_row_with_the_cost_that_remains(
    tmp_path: Path, served_from_rows: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DELETE /api/corpus/runs/<id> re-aggregates the manifest's cost_rollup through
    write_corpus_manifest: served from rows, the row follows the file."""
    from podcast_scraper.server.routes import corpus_rollback

    parent = tmp_path / "corpus"
    show = parent / "feeds" / "rss_show"
    for run_id, idx, cost in (("R1", 1, 2.0), ("R2", 2, 3.0)):
        run = show / f"run_{run_id}"
        (run / "metadata").mkdir(parents=True)
        (run / "transcripts").mkdir(parents=True)
        name = f"{idx:04d} - Ep {idx}"
        (run / "transcripts" / f"{name}.txt").write_text("hello", encoding="utf-8")
        (run / "metadata" / f"{name}.metadata.json").write_text(
            json.dumps({"episode": {"guid": f"g{idx}", "episode_id": f"ep-{idx}"}}),
            encoding="utf-8",
        )
        (run / "metrics.json").write_text(json.dumps({"llm_gi_cost_usd": cost}), encoding="utf-8")
    write_corpus_manifest(str(parent), [])
    assert _row(served_from_rows)["cost_rollup"]["total_cost_usd"] == 5.0
    monkeypatch.setattr(
        corpus_rollback, "queue_corpus_reindex", lambda *a, **k: {"job_id": "j", "status": "queued"}
    )
    monkeypatch.setattr(corpus_rollback, "require_job_queue", lambda _app: None)
    app = create_app(parent, static_dir=False)
    app.state.operator_api_key = "k"
    client = TestClient(app)
    client.headers["X-Operator-Key"] = "k"

    got = client.request(
        "DELETE", "/api/corpus/runs/R1", params={"path": str(parent), "confirm": "R1"}
    )

    assert got.status_code == 202, got.text
    on_disk = json.loads((parent / CORPUS_MANIFEST_FILE).read_text(encoding="utf-8"))
    assert on_disk["cost_rollup"]["total_cost_usd"] == 3.0
    assert _row(served_from_rows) == on_disk
