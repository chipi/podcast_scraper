"""CUT-L1 end to end with a real lease (#2759's LOW note c): another job holds ``corpus``
exclusive, so the metadata stage's strict sync is refused and deferred to the run's end. The
end-of-run retry then lands it when the lease is gone (the episode stays ok and is completed in the
work list) or keeps it for a later run while the lease is still held (the episode fails)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Connection

from podcast_scraper.db import corpus_writer
from podcast_scraper.workflow import orchestration
from podcast_scraper.workflow.metrics import Metrics
from tests.integration.workflow.test_metadata_corpus_sync import (  # noqa: F401
    _fresh_worklist,
    _generate,
    _requested,
    TRANSCRIPT,
)
from tests.unit.podcast_scraper.db.test_corpus_writer import (  # noqa: F401
    corpus_held,
    pipeline_db,
)
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401


def _deferred_under_a_held_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Metrics, str]:
    monkeypatch.setenv(corpus_writer.ENV_STRICT, "1")
    transcript = tmp_path / TRANSCRIPT
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text("Hello.\n", encoding="utf-8")
    metrics = Metrics()
    metadata_path = _generate(tmp_path, pipeline_metrics=metrics)
    assert metadata_path is not None
    assert corpus_writer.OUTCOMES["lease_refused"] == 1
    assert list(metrics.corpus_sync_deferred) == [str(metadata_path)]
    (status,) = metrics.episode_statuses
    assert status.status == "ok"
    return metrics, str(metadata_path)


def _items(conn: Connection) -> int:  # noqa: F811
    conn.rollback()
    count: int = conn.execute(text("SELECT count(*) FROM corpus.content_items")).scalar_one()
    return count


@pytest.mark.integration
def test_a_sync_refused_by_a_held_lease_lands_at_the_runs_end_once_the_lease_is_gone(
    pipeline_db: None,  # noqa: F811
    corpus_held: Callable[[], object],  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = _requested()
    metrics, _ = _deferred_under_a_held_lease(tmp_path, monkeypatch)
    assert _items(conn) == 0 and report.completed == set()

    corpus_held()
    orchestration._flush_corpus_deferred(str(tmp_path), metrics)

    (status,) = metrics.episode_statuses
    assert (status.status, status.error_type) == ("ok", None)
    assert report.completed == report.requested
    assert _items(conn) == 1
    assert not (tmp_path / corpus_writer.DEFERRED_FILE).exists()


@pytest.mark.integration
def test_a_sync_refused_by_a_lease_still_held_at_the_runs_end_fails_and_is_kept(
    pipeline_db: None,  # noqa: F811
    corpus_held: Callable[[], object],  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = _requested()
    metrics, metadata_path = _deferred_under_a_held_lease(tmp_path, monkeypatch)

    orchestration._flush_corpus_deferred(str(tmp_path), metrics)

    (status,) = metrics.episode_statuses
    assert (status.status, status.error_type) == ("failed", "CorpusSyncDeferred")
    assert report.completed == set()
    assert _items(conn) == 0
    assert corpus_writer.deferred_in(str(tmp_path)) == {metadata_path}
