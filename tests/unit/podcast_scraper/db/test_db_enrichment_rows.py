"""An enricher's outputs onto the rows after its run (db.enrichment_rows): a build is read from
every served item's metadata file, so an episode this run did not touch keeps its output, and the
outcome follows the row writer's failure rule."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import corpus_writer, enrichment_rows, leases, projections, settings
from podcast_scraper.db.importers.corpus_enrichments import publish_enrichments, read_enrichments
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.enrichment.executor import EnrichmentExecutor
from podcast_scraper.enrichment.protocol import EnricherResult, EnricherScope, STATUS_SKIPPED
from tests.unit.enrichment.test_executor import _build_executor, _bundle, _manifest, _OkEnricher
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY
from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus, _envelope, _RUN

_META = f"feeds/rss_example/{_RUN}/metadata/0001 - One.metadata.json"
_OUT = f"feeds/rss_example/{_RUN}/metadata/enrichments/0001 - One.episode_note.json"


class _SkipEnricher(_OkEnricher):
    """Runs and writes no envelope, as the staleness gate's skip leaves it."""

    async def enrich(self, **_kw: Any) -> EnricherResult:
        return EnricherResult(status=STATUS_SKIPPED)


def _episode_output(root: Path, value: int) -> None:
    path = root / _OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _envelope("episode_note", {"episode_id": "ep-1", "v": value})
    path.write_text(json.dumps(payload), encoding="utf-8")


def _published(conn: Connection) -> list[tuple[Any, ...]]:  # noqa: F811
    return [
        tuple(r)
        for r in conn.execute(
            text(
                "SELECT o.enricher_id, o.output->>'v' FROM corpus.enrichment_outputs o"
                " JOIN corpus.enrichment_builds b USING (build_id)"
                " WHERE b.state = 'published' AND o.item_id IS NOT NULL ORDER BY 1"
            )
        ).all()
    ]


def test_a_publish_over_every_served_metadata_file_keeps_an_untouched_episode(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _episode_output(tmp_path, 1)
    import_corpus(conn, tmp_path, registry=_REGISTRY)
    relpaths = enrichment_rows.served_metadata_relpaths(conn)
    assert relpaths == [_META]
    # This run's episodes (none here) would drop the episode's output; every served one keeps it.
    _episode_output(tmp_path, 2)
    publish_enrichments(conn, read_enrichments(tmp_path, relpaths), "episode_note")
    assert _published(conn) == [("episode_note", "2")]
    conn.rollback()


def test_publish_after_run_publishes_on_the_pipeline_engine_under_its_leases(
    pipeline_db: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _episode_output(tmp_path, 3)
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        import_corpus(db, tmp_path, registry=_REGISTRY)
    other = enrichment_rows.enricher_resource("episode_note")
    leases.acquire(engine, [leases.LeaseRequest(other, leases.EXCLUSIVE)], "another:t")
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note") == "lease_refused"
    leases.release(engine, "another:t")
    engine.dispose()
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note") == "published"
    assert _published(conn) == [("episode_note", "3")]
    assert conn.execute(text("SELECT count(*) FROM corpus.job_leases")).scalar_one() == 0
    assert enrichment_rows.pending(tmp_path) == set()


def test_publish_after_run_counts_its_outcome_and_raises_only_when_strict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    enrichment_rows.OUTCOMES.clear()
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: False)
    assert enrichment_rows.publish_after_run(tmp_path, "x") == "not_configured"
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: True)
    after: list[str] = []

    def built() -> str:
        after.append("built")
        return "published"

    monkeypatch.setattr(projections, "after_batch", built)
    monkeypatch.setattr(enrichment_rows, "_publish", lambda root, enricher_id, touched: (1, set()))
    assert enrichment_rows.publish_after_run(tmp_path, "x") == "published"
    assert after == []
    assert enrichment_rows.publish_after_run(tmp_path, "topic_theme_clusters") == "published"
    # The groupings' enricher is followed by the projections, so reach counts its new build.
    assert after == ["built"]

    def refused(root: Path, enricher_id: str, touched: set[str]) -> None:
        raise leases.LeaseRefused("held")

    def broken(root: Path, enricher_id: str, touched: set[str]) -> None:
        raise RuntimeError("database down")

    monkeypatch.setattr(enrichment_rows, "_publish", refused)
    assert enrichment_rows.publish_after_run(tmp_path, "x") == "lease_refused"
    monkeypatch.setattr(enrichment_rows, "_publish", broken)
    monkeypatch.delenv(corpus_writer.ENV_STRICT, raising=False)
    assert enrichment_rows.publish_after_run(tmp_path, "x") == "failed"
    monkeypatch.setenv(corpus_writer.ENV_STRICT, "1")
    with pytest.raises(corpus_writer.SyncFailed):
        enrichment_rows.publish_after_run(tmp_path, "x")
    assert enrichment_rows.OUTCOMES == {
        "not_configured": 1,
        "published": 2,
        "lease_refused": 1,
        "failed": 2,
    }


def test_a_run_publishes_each_enricher_that_wrote_with_the_episodes_it_wrote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Through run(): _write_envelope records the enricher and its episodes, and the phase calls
    # the publish after each enricher. An enricher that wrote nothing this run is not published.
    published: dict[str, set[str]] = {}

    def publish(root: Path, enricher_id: str, *, touched: set[str]) -> str:
        published[enricher_id] = set(touched)
        return "published"

    monkeypatch.setattr(enrichment_rows, "publish_after_run", publish)
    ep = _OkEnricher(_manifest("episode_x", scope=EnricherScope.EPISODE, writes="ep.json"))
    corpus = _OkEnricher(_manifest("corpus_x", scope=EnricherScope.CORPUS))
    idle = _SkipEnricher(_manifest("idle_x", scope=EnricherScope.CORPUS))
    executor = _build_executor(tmp_path, enrichers=[ep, corpus, idle])
    # What a previous run on this executor wrote is not this run's.
    executor._wrote = {"episode_x": {"metadata/old.metadata.json"}, "idle_x": set()}
    bundles = [_bundle(tmp_path, "0001 - ep"), _bundle(tmp_path, "0002 - ep")]
    asyncio.run(executor.run(episode_bundles=bundles))
    assert published == {
        "episode_x": {"metadata/0001 - ep.metadata.json", "metadata/0002 - ep.metadata.json"},
        "corpus_x": set(),
    }


def test_a_publish_that_did_not_land_is_retried_by_a_run_that_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The staleness gate skips an enricher whose inputs did not change: its next run writes no
    # envelope, so without the pending set its files would stay newer than its build.
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: True)
    attempts: list[str] = []

    def refused(root: Path, enricher_id: str, touched: set[str]) -> None:
        attempts.append(enricher_id)
        raise leases.LeaseRefused("held")

    monkeypatch.setattr(enrichment_rows, "_publish", refused)
    monkeypatch.delenv(corpus_writer.ENV_STRICT, raising=False)
    first = EnrichmentExecutor(corpus_root=tmp_path, registry=MagicMock(), enricher_set=MagicMock())
    first._wrote["note"] = set()
    asyncio.run(first._publish_rows("note"))
    assert enrichment_rows.pending(tmp_path) == {"note"}

    monkeypatch.setattr(enrichment_rows, "_publish", lambda root, enricher_id, touched: (1, set()))
    gated = EnrichmentExecutor(corpus_root=tmp_path, registry=MagicMock(), enricher_set=MagicMock())
    asyncio.run(gated._publish_rows("note"))
    asyncio.run(gated._publish_rows("other"))
    assert attempts == ["note"]
    assert enrichment_rows.pending(tmp_path) == set()


@pytest.mark.parametrize("body", ["{not json", '{"note": 1}', "[1, 2]"])
def test_an_unreadable_pending_file_is_set_aside_and_that_run_publishes_every_enricher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: str
) -> None:
    # Database's review of #2616: a corrupt file raised inside _publish_rows and failed the run.
    # Which enrichers it named is lost, so the run publishes each one it runs rather than
    # rewriting the file from an empty set (audit of #2620).
    path = enrichment_rows.pending_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(body, encoding="utf-8")
    assert enrichment_rows.pending(tmp_path) == set()
    published: list[str] = []

    def publish(root: Path, enricher_id: str, *, touched: set[str]) -> str:
        published.append(enricher_id)
        return "published"

    monkeypatch.setattr(enrichment_rows, "publish_after_run", publish)
    idle = _SkipEnricher(_manifest("idle_x", scope=EnricherScope.CORPUS))
    executor = _build_executor(tmp_path, enrichers=[idle])
    asyncio.run(executor.run())
    assert published == ["idle_x"]
    assert not path.exists()
    assert path.with_name(path.name + ".unreadable").read_text(encoding="utf-8") == body
    # The next run reads no pending file: nothing is published for an enricher that wrote none.
    published.clear()
    asyncio.run(_build_executor(tmp_path, enrichers=[idle]).run())
    assert published == []
    assert enrichment_rows.take_unreadable(tmp_path) is False


def test_a_failed_publish_stays_pending_under_strict_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: True)

    def broken(root: Path, enricher_id: str, touched: set[str]) -> None:
        raise RuntimeError("database down")

    monkeypatch.setattr(enrichment_rows, "_publish", broken)
    monkeypatch.setenv(corpus_writer.ENV_STRICT, "1")
    with pytest.raises(corpus_writer.SyncFailed):
        enrichment_rows.publish_after_run(tmp_path, "note")
    assert enrichment_rows.pending(tmp_path) == {"note"}


def test_a_left_out_episode_is_checked_again_by_a_retry_that_wrote_nothing(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Audit of #2616, and database's review of #2632: the build reads served items only, so an
    # episode whose row is not served yet is not in it. The retry run's staleness gate skips the
    # episode, so it touches nothing; the pending entry must still remember the episode.
    _corpus(tmp_path)
    _episode_output(tmp_path, 4)
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        import_corpus(db, tmp_path, registry=_REGISTRY)
        db.execute(text("UPDATE corpus.content_items SET served = 0, unusable = true"))
    with caplog.at_level("WARNING", logger=enrichment_rows.__name__):
        got = enrichment_rows.publish_after_run(tmp_path, "episode_note", touched={_META})
    assert got == "left_out"
    assert enrichment_rows.left_out(tmp_path, "episode_note") == {_META}
    assert _META in caplog.text and "pending since" in caplog.text
    # The retry writes nothing: the episode is still checked, and still not served.
    again = enrichment_rows.publish_after_run(tmp_path, "episode_note")
    assert again == "left_out"
    assert enrichment_rows.pending(tmp_path) == {"episode_note"}
    with engine.begin() as db:
        db.execute(text("UPDATE corpus.content_items SET served = 1, unusable = false"))
    engine.dispose()
    # Served now: the retry that wrote nothing publishes it and clears the entry.
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note") == "published"
    assert _published(conn) == [("episode_note", "4")]
    assert enrichment_rows.pending(tmp_path) == set()


def test_a_refused_publish_keeps_the_left_out_files_and_the_first_pending_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: True)
    monkeypatch.setattr(
        enrichment_rows, "_publish", lambda root, enricher_id, touched: (1, set(touched))
    )
    assert enrichment_rows.publish_after_run(tmp_path, "note", touched={"a.json"}) == "left_out"
    path = enrichment_rows.pending_path(tmp_path)
    first = json.loads(path.read_text(encoding="utf-8"))

    def refused(root: Path, enricher_id: str, touched: set[str]) -> None:
        raise leases.LeaseRefused("held")

    monkeypatch.setattr(enrichment_rows, "_publish", refused)
    assert enrichment_rows.publish_after_run(tmp_path, "note") == "lease_refused"
    assert json.loads(path.read_text(encoding="utf-8")) == first
    assert first["note"]["left_out"] == ["a.json"] and first["note"]["since"]


def test_the_pending_file_of_2620_a_list_of_ids_still_reads(tmp_path: Path) -> None:
    path = enrichment_rows.pending_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('["a", "b"]', encoding="utf-8")
    assert enrichment_rows.pending(tmp_path) == {"a", "b"}
    assert enrichment_rows.left_out(tmp_path, "a") == set()
    assert enrichment_rows.take_unreadable(tmp_path) is False


def test_a_pending_file_corrupted_during_the_run_is_set_aside_by_the_next_mark(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: True)

    def refused(root: Path, enricher_id: str, touched: set[str]) -> None:
        raise leases.LeaseRefused("held")

    monkeypatch.setattr(enrichment_rows, "_publish", refused)
    path = enrichment_rows.pending_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{torn", encoding="utf-8")
    assert enrichment_rows.publish_after_run(tmp_path, "note") == "lease_refused"
    assert path.with_name(path.name + ".unreadable").read_text(encoding="utf-8") == "{torn"
    assert enrichment_rows.pending(tmp_path) == {"note"}


def test_an_enricher_with_no_readable_output_publishes_nothing_and_is_no_longer_pending(
    pipeline_db: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        import_corpus(db, tmp_path, registry=_REGISTRY)
    engine.dispose()
    # Pending from a refused publish, with nothing left out: nothing to publish clears it, so
    # later runs stop reading every served envelope for nothing (database's review of #2632).
    path = enrichment_rows.pending_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('["episode_note"]', encoding="utf-8")
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note") == "nothing_to_publish"
    assert _published(conn) == []
    assert enrichment_rows.pending(tmp_path) == set()
    # An episode it wrote that no build could hold has not landed.
    unheld = enrichment_rows.publish_after_run(tmp_path, "episode_note", touched={_META})
    assert unheld == "left_out"
    assert enrichment_rows.pending(tmp_path) == {"episode_note"}
