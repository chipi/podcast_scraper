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
    MultiFeedFeedResult,
    upsert_corpus_manifest_feed,
    utc_iso_now,
    write_corpus_manifest,
)
from tests._database import worker_database_url

pytestmark = [pytest.mark.integration]

_A, _B, _C = (f"https://{h}.example/feed.xml" for h in ("a", "b", "c"))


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
        conn.execute(delete(corpus_meta).where(corpus_meta.c.key == "corpus_manifest"))
    try:
        yield engine
    finally:
        with engine.begin() as conn:
            conn.execute(delete(corpus_meta).where(corpus_meta.c.key == "corpus_manifest"))
        engine.dispose()


def _row(engine: Any) -> Any:
    with engine.connect() as conn:
        return conn.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == "corpus_manifest")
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
