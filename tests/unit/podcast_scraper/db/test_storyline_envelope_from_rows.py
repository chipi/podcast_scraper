"""Served from rows, the storyline file's envelope is the run's, after a nightly too (item 67).

Over rows ``topic_theme_clusters`` hands its storylines to the publish as the bare document
(``payloads={STORYLINES: doc}``, no ``enricher_id``), so the cluster build the nightly publishes
keeps no envelope, and the storyline file served from rows had no ``status`` and no
``enricher_version``.
``/enrichment/stats`` and the MCP ``corpus_status`` read that file and reported the enricher
``never_ran`` and ``enricher_version_changed`` every night it ran (prod, 2026-12-23: builds 148 and
163 published; ``reenrich_recommended`` true). The envelope is the enricher's own published build's,
which the same nightly publishes, when the cluster build kept none.
"""

from __future__ import annotations

import contextlib
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper import perf_cache
from podcast_scraper.db.importers.corpus_enrichments import EnricherOutputs, publish_enrichments
from podcast_scraper.db.importers.corpus_groupings import Groupings, publish_groupings, STORYLINES
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.server import corpus_access
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY
from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus, _json

pytestmark = pytest.mark.usefixtures("conn")

ENRICHER = "topic_theme_clusters"


def _storylines() -> dict[str, Any]:
    return {"clusters": [], "cluster_count": 0, "registry": {"next_id": 1, "storylines": {}}}


def _envelope(version: str, computed_at: str) -> dict[str, Any]:
    return {
        "enricher_id": ENRICHER,
        "enricher_version": version,
        "computed_at": computed_at,
        "schema_version": "2",
        "status": "ok",
        "data": _storylines(),
    }


@contextlib.contextmanager
def _served_by(conn: Connection, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:  # noqa: F811
    """The file view's reads go to the test's connection (its transaction is never committed).

    Settled: the rows harness neither imports nor checks for change. Its import runs on its own
    connection, and after an earlier test left a root imported it bumped the corpus revision this
    uncommitted transaction holds, waiting on it for good (gates-changed hung 57 min, 2026-12-23).
    """
    from podcast_scraper.db import engines
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", lambda _engine: contextlib.nullcontext(conn))
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    perf_cache.clear(corpus_access._ARTIFACT_NS)
    try:
        with corpus_rows_settled():
            yield
    finally:
        perf_cache.clear(corpus_access._ARTIFACT_NS)


def _nightly(conn: Connection, version: str, computed_at: str) -> None:  # noqa: F811
    """What a nightly over rows publishes: the enricher's build, then the storylines it handed over
    as a bare document (enrichment_rows.publish_after_run)."""
    written = publish_enrichments(
        conn,
        EnricherOutputs(
            envelopes={corpus_access.STORYLINES_RELPATH: _envelope(version, computed_at)}
        ),
        ENRICHER,
        bump=False,
    )
    assert written.build_id is not None
    assert publish_groupings(
        conn, Groupings(payloads={STORYLINES: _storylines()}), bump=False
    ).build_id


def _instant(iso: str) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def _served(tmp_path: Path) -> dict[str, Any]:
    served = corpus_access.load_json_artifact(tmp_path / "absent", corpus_access.STORYLINES_RELPATH)
    assert served is not None
    return served


def test_after_a_nightly_the_storyline_file_carries_the_runs_envelope(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _json(tmp_path, corpus_access.STORYLINES_RELPATH, _envelope("1.3.0", "2026-11-16T03:56:23Z"))
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    _nightly(conn, "1.4.0", "2026-12-23T07:10:26Z")
    with _served_by(conn, monkeypatch):
        served = _served(tmp_path)
    assert served["status"] == "ok"
    assert served["enricher_version"] == "1.4.0"
    # From the build, as every corpus envelope served from rows: an ISO time with its offset.
    assert _instant(served["computed_at"]) == _instant("2026-12-23T07:10:26Z")
    conn.rollback()


def test_an_imported_build_keeps_the_envelope_the_import_kept(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _json(tmp_path, corpus_access.STORYLINES_RELPATH, _envelope("1.3.0", "2026-11-16T03:56:23Z"))
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    with _served_by(conn, monkeypatch):
        served = _served(tmp_path)
    assert (served["status"], served["enricher_version"]) == ("ok", "1.3.0")
    assert served["computed_at"] == "2026-11-16T03:56:23Z"
    conn.rollback()


def test_the_envelope_carries_no_second_copy_of_the_data(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _corpus(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    _nightly(conn, "1.4.0", "2026-12-23T07:10:26Z")
    with _served_by(conn, monkeypatch):
        served = _served(tmp_path)
    assert set(served["data"]) >= {"clusters"}
    assert "registry" not in served["data"]
    conn.rollback()


def test_the_handed_storylines_publish_with_the_runs_envelope(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """At the cause: the storylines a run hands over bare are published under that run's envelope,
    so the cluster build itself keeps it, for every reader."""
    from podcast_scraper.db import enrichment_rows
    from podcast_scraper.db.intents import cluster_build_meta

    _corpus(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    run = enrichment_rows.RunOutputs(
        writes=corpus_access.STORYLINES_RELPATH,
        envelopes={corpus_access.STORYLINES_RELPATH: _envelope("1.4.0", "2026-12-23T07:10:26Z")},
        groupings=Groupings(payloads={STORYLINES: _storylines()}),
    )
    handed = enrichment_rows.handed_groupings(run)
    assert handed is not None
    assert publish_groupings(conn, handed, bump=False).build_id
    meta = cluster_build_meta(conn, "storyline")
    assert meta is not None
    kept = meta["stats"]["envelope"]
    assert (kept["status"], kept["enricher_version"]) == ("ok", "1.4.0")
    assert "data" not in kept
    conn.rollback()


def test_handed_storylines_already_in_an_envelope_are_left_as_they_are() -> None:
    from podcast_scraper.db import enrichment_rows

    wrapped = _envelope("1.4.0", "2026-12-23T07:10:26Z")
    run = enrichment_rows.RunOutputs(
        writes=corpus_access.STORYLINES_RELPATH,
        envelopes={corpus_access.STORYLINES_RELPATH: _envelope("9.9.9", "2026-12-24T00:00:00Z")},
        groupings=Groupings(payloads={STORYLINES: wrapped}),
    )
    handed = enrichment_rows.handed_groupings(run)
    assert handed is not None and handed.payloads[STORYLINES] is wrapped


def test_a_run_with_no_envelope_hands_its_storylines_unchanged() -> None:
    from podcast_scraper.db import enrichment_rows

    bare = _storylines()
    run = enrichment_rows.RunOutputs(
        writes=corpus_access.STORYLINES_RELPATH,
        envelopes={},
        groupings=Groupings(payloads={STORYLINES: bare}),
    )
    handed = enrichment_rows.handed_groupings(run)
    assert handed is not None and handed.payloads[STORYLINES] is bare


def test_a_nightly_publish_keeps_the_runs_envelope_on_the_cluster_build(
    pipeline_db: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Through ``publish_after_run``, as the executor calls it over rows."""
    from sqlalchemy import create_engine

    from podcast_scraper.db import enrichment_rows
    from podcast_scraper.db.intents import cluster_build_meta
    from podcast_scraper.db.settings import normalize_url

    _corpus(tmp_path)
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        import_corpus(db, tmp_path, registry=_REGISTRY, unlisted="review")
    engine.dispose()
    run = enrichment_rows.RunOutputs(
        writes=corpus_access.STORYLINES_RELPATH,
        envelopes={corpus_access.STORYLINES_RELPATH: _envelope("1.4.0", "2026-12-23T07:10:26Z")},
        groupings=Groupings(payloads={STORYLINES: _storylines()}),
    )
    assert enrichment_rows.publish_after_run(tmp_path, ENRICHER, run=run) == "published"
    meta = cluster_build_meta(conn, "storyline")
    assert meta is not None
    kept = meta["stats"]["envelope"]
    assert (kept["status"], kept["enricher_version"]) == ("ok", "1.4.0")
