"""An enricher's outputs onto the rows after its run (db.enrichment_rows): a build is read from
every served item's metadata file (over rows: the run's outputs and the published build's), so an
episode this run did not touch keeps its output, and the outcome follows the row writer's failure
rule."""

from __future__ import annotations

import asyncio
import json
import shutil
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
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.executor import EnrichmentExecutor
from podcast_scraper.enrichment.protocol import (
    EnricherResult,
    EnricherScope,
    EpisodeArtifactBundle,
    STATUS_SKIPPED,
)
from tests.unit.enrichment.test_executor import _build_executor, _bundle, _manifest, _OkEnricher
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY, _write as _write_episode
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
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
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
        import_corpus(db, tmp_path, registry=_REGISTRY, unlisted="review")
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
    # The groupings' publish builds no projections: the run builds them once, at its end, after
    # the identity build too (batch 3 item 43; enrichment.cli.run_cli).
    assert after == []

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
        import_corpus(db, tmp_path, registry=_REGISTRY, unlisted="review")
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
        import_corpus(db, tmp_path, registry=_REGISTRY, unlisted="review")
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


_INPUTS = "enrichment_inputs:episode_note"
_NOTE_WRITES = "episode_note.json"


def _note(value: int, fingerprint: str | None = None) -> dict[str, Any]:
    payload = _envelope("episode_note", {"episode_id": "ep-1", "v": value})
    if fingerprint is not None:
        payload["input_fingerprint"] = fingerprint
    return payload


def _fingerprinted_output(root: Path, value: int, fingerprint: str) -> None:
    path = root / _OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_note(value, fingerprint)), encoding="utf-8")


def _run(*envelopes: tuple[str, dict[str, Any]]) -> enrichment_rows.RunOutputs:
    return enrichment_rows.RunOutputs(writes=_NOTE_WRITES, envelopes=dict(envelopes))


def _meta(conn: Connection, key: str) -> Any:  # noqa: F811
    return conn.execute(
        text("SELECT value FROM corpus.corpus_meta WHERE key = :k"), {"k": key}
    ).scalar_one_or_none()


def _published_build(conn: Connection, enricher_id: str) -> Any:  # noqa: F811
    return conn.execute(
        text(
            "SELECT build_id FROM corpus.enrichment_builds"
            " WHERE enricher_id = :e AND state = 'published'"
        ),
        {"e": enricher_id},
    ).scalar_one_or_none()


def _imported(url: str, root: Path) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        import_corpus(db, root, registry=_REGISTRY, unlisted="review")
    engine.dispose()


def _write(url: str, sql: str, **params: Any) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        db.execute(text(sql), params)
    engine.dispose()


_ENTRY = {"input_fingerprint": "fp-1", "enricher_version": "1.0.0", "schema_version": "1.0"}


def test_a_failed_publish_leaves_the_inputs_map_with_the_build_it_was_written_for(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _corpus(tmp_path)
    _imported(url, tmp_path)
    _fingerprinted_output(tmp_path, 1, "fp-1")
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note") == "published"
    first = _published_build(conn, "episode_note")
    # Keyed by the item's natural id: both the publish and the seed know it.
    assert _meta(conn, _INPUTS) == {"build_id": first, "fingerprints": {"ep-1": _ENTRY}}

    # The publish fails after the build and its map are both written: neither lands.
    _fingerprinted_output(tmp_path, 2, "fp-2")
    real = enrichment_rows._write_inputs

    def then_fail(*args: Any, **kwargs: Any) -> None:
        real(*args, **kwargs)
        raise RuntimeError("after the map")

    monkeypatch.setattr(enrichment_rows, "_write_inputs", then_fail)
    monkeypatch.delenv(corpus_writer.ENV_STRICT, raising=False)
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note") == "failed"
    assert _published_build(conn, "episode_note") == first
    assert _meta(conn, _INPUTS) == {"build_id": first, "fingerprints": {"ep-1": _ENTRY}}
    assert _published(conn) == [("episode_note", "1")]


@pytest.fixture
def over_rows(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from podcast_scraper.db import engines

    monkeypatch.setenv(settings.ENV_CORPUS_RO_URL, url)
    monkeypatch.setenv(settings.ENV_SERVED_FROM_ROWS, "1")
    engines.reset_engines()


def _decide(executor: EnrichmentExecutor, enricher: Any, bundle: Any) -> tuple[bool, str]:
    from podcast_scraper.enrichment.executor import ExecutorOptions

    decision = executor._staleness_for(enricher, bundle, ExecutorOptions())
    return decision.should_run, decision.reason


def test_a_published_build_and_its_map_mark_a_re_run_episode_current(
    over_rows: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    from podcast_scraper.enrichment.paths import discover_episode_bundles
    from podcast_scraper.enrichment.staleness import bundle_input_fingerprint

    _corpus(tmp_path)
    _imported(url, tmp_path)
    note = _OkEnricher(_manifest("episode_note", scope=EnricherScope.EPISODE, writes=_NOTE_WRITES))
    executor = _build_executor(tmp_path, enrichers=[note])
    [bundle] = discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
    assert bundle.item_id is not None
    assert _decide(executor, note, bundle) == (True, "no_previous_output")

    fingerprint = bundle_input_fingerprint(bundle)
    assert fingerprint
    published = enrichment_rows.publish_after_run(
        tmp_path, "episode_note", run=_run((_OUT, _note(1, fingerprint)))
    )
    assert published == "published"
    assert not (tmp_path / _OUT).exists()
    assert _decide(executor, note, bundle) == (False, "inputs_unchanged")

    # A map written for another build says nothing about the published one.
    _write(
        url,
        "UPDATE corpus.corpus_meta SET value = jsonb_set(value, '{build_id}', '0') WHERE key = :k",
        k=_INPUTS,
    )
    assert _decide(executor, note, bundle) == (True, "inputs_not_for_published_build")


_OUT_2 = f"feeds/rss_example/{_RUN}/metadata/enrichments/0002 - Two.episode_note.json"


def _note_2(value: int, fingerprint: str) -> dict[str, Any]:
    payload = _envelope("episode_note", {"episode_id": "ep-2", "v": value})
    payload["input_fingerprint"] = fingerprint
    return payload


def test_a_publish_over_rows_keeps_a_skipped_episode_from_the_published_build(
    over_rows: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    # The run wrote no envelope for ep-1 (the staleness gate skipped it) and re-ran ep-2: the new
    # build takes ep-1, and its recorded fingerprint, from the published build's rows. No file
    # is read, none is written.
    _corpus(tmp_path)
    _write_episode(
        tmp_path, _RUN, "0002 - Two", _episode(episode_id="ep-2", guid="guid-2"), "Hi.\n"
    )
    _imported(url, tmp_path)
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    both = _run((_OUT, _note(7, "fp-7")), (_OUT_2, _note_2(8, "fp-8")))
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note", run=both) == "published"
    first = _published_build(conn, "episode_note")
    rerun = _run((_OUT_2, _note_2(9, "fp-9")))
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note", run=rerun) == "published"
    after = _published_build(conn, "episode_note")
    assert after != first
    assert sorted(_published(conn)) == [("episode_note", "7"), ("episode_note", "9")]
    assert _meta(conn, _INPUTS) == {
        "build_id": after,
        "fingerprints": {
            "ep-1": {**_ENTRY, "input_fingerprint": "fp-7"},
            "ep-2": {**_ENTRY, "input_fingerprint": "fp-9"},
        },
    }
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


def test_a_publish_over_rows_with_no_run_outputs_publishes_nothing(
    over_rows: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    # Over rows a run's outputs exist only in the run, and the corpus dir holds none to read.
    _corpus(tmp_path)
    _imported(url, tmp_path)
    _fingerprinted_output(tmp_path, 1, "fp-1")
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note") == "nothing_to_publish"
    assert _published(conn) == []
    assert not enrichment_rows.pending_path(tmp_path).exists()


def test_the_seed_records_the_inputs_of_each_published_build_from_the_rows(
    over_rows: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    from podcast_scraper.enrichment.paths import discover_episode_bundles
    from podcast_scraper.enrichment.staleness import item_input_fingerprint

    _corpus(tmp_path)
    _episode_output(tmp_path, 1)  # imported as the published build, with no inputs map
    _imported(url, tmp_path)
    note = _OkEnricher(_manifest("episode_note", scope=EnricherScope.EPISODE, writes=_NOTE_WRITES))
    executor = _build_executor(tmp_path, enrichers=[note])
    [bundle] = discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
    assert _decide(executor, note, bundle) == (True, "inputs_not_for_published_build")

    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        seeded = enrichment_rows.seed_enrichment_inputs(db, schema_version="1.0")
    assert seeded == enrichment_rows.InputsSeeded({"episode_note": 1}, {})
    build = _published_build(conn, "episode_note")
    assert bundle.item_id is not None
    entry = {**_ENTRY, "input_fingerprint": item_input_fingerprint(bundle.item_id)}
    assert _meta(conn, _INPUTS) == {"build_id": build, "fingerprints": {"ep-1": entry}}
    assert _decide(executor, note, bundle) == (False, "inputs_unchanged")
    # A second seed leaves a map already written for the published build.
    with engine.begin() as db:
        assert enrichment_rows.seed_enrichment_inputs(
            db, schema_version="1.0"
        ) == enrichment_rows.InputsSeeded({}, {})
    engine.dispose()

    _write(
        url,
        "UPDATE corpus.content_items SET published_at = published_at + interval '1 day'"
        " WHERE item_id = :i",
        i=bundle.item_id,
    )
    assert _decide(executor, note, bundle) == (True, "inputs_changed")


def test_over_rows_the_derivation_manifest_and_the_fingerprints_are_rows(
    over_rows: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    from podcast_scraper import corpus_delta
    from podcast_scraper.enrichment.paths import discover_episode_bundles

    _corpus(tmp_path)
    _imported(url, tmp_path)
    [bundle] = discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
    fresh = corpus_delta.fingerprint_bundles([bundle])
    # The rows' KG is hashed, not two absent files.
    absent = corpus_delta.episode_derivation_fingerprint(
        EpisodeArtifactBundle(bundle.metadata_path, None, None, None, "x", "x")
    )
    assert fresh[bundle.episode_id] != absent
    corpus_delta.write_fingerprint_manifest(tmp_path, fresh)
    assert not corpus_delta.manifest_path(tmp_path).exists()
    assert _meta(conn, corpus_delta.MANIFEST_KEY) == {
        "schema": corpus_delta.FINGERPRINT_SCHEMA_VERSION,
        "fingerprints": fresh,
    }
    assert corpus_delta.compute_corpus_delta(tmp_path).is_empty


def test_over_rows_a_delta_cursor_is_written_once_its_build_is_published(
    over_rows: None,
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = MagicMock()
    registry.get.return_value.manifest.writes = "note.json"
    executor = EnrichmentExecutor(corpus_root=tmp_path, registry=registry, enricher_set=MagicMock())
    outcomes = iter(["failed", "published"])
    monkeypatch.setattr(
        enrichment_rows, "publish_after_run", lambda root, eid, **_kw: next(outcomes)
    )

    def run_and_publish() -> None:
        executor._write_incremental_cursor("note", "1.0.0", {"ep-1": "fp"})
        assert not executor._incremental_cursor_path("note").exists()
        executor._payloads["note"] = {"enrichments/note.json": {}}
        asyncio.run(executor._publish_rows("note"))

    run_and_publish()
    assert _meta(conn, "enrichment_cursor:note") is None
    assert executor._load_incremental_cursor("note", "1.0.0") is None
    run_and_publish()
    assert executor._load_incremental_cursor("note", "1.0.0") == {"ep-1": "fp"}
    assert executor._load_incremental_cursor("note", "2.0.0") is None


_PHOTO = {
    "owner_kind": "entity",
    "owner": "person:ann",
    "role": "photo",
    "path": "person_images/ann.png",
    "attrs": {"artist": "A"},
}


def _assets(conn: Connection) -> list[tuple[Any, ...]]:  # noqa: F811
    return [
        tuple(r)
        for r in conn.execute(
            text(
                "SELECT a.owner_kind, e.natural_id, a.role, a.path, a.attrs FROM corpus.assets a"
                " JOIN corpus.entities e ON e.entity_id = a.owner_id AND a.owner_kind = 'entity'"
            )
        ).all()
    ]


@pytest.mark.parametrize("stored", [True, False])
def test_the_images_a_run_lists_are_registered_by_its_publish_or_it_fails(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored: bool,
) -> None:
    _corpus(tmp_path)
    _imported(url, tmp_path)  # its KG names person:ann
    assets = tmp_path / "assets"
    (assets / "person_images").mkdir(parents=True)
    if stored:
        (assets / "person_images/ann.png").write_bytes(b"ann")
    monkeypatch.setenv(settings.ENV_ASSETS_ROOT, str(assets))
    path = tmp_path / _OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _note(1)
    payload["assets"] = [_PHOTO]
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.delenv(corpus_writer.ENV_STRICT, raising=False)
    outcome = enrichment_rows.publish_after_run(tmp_path, "episode_note")
    if stored:
        assert outcome == "published"
        assert _assets(conn) == [
            ("entity", "person:ann", "photo", "person_images/ann.png", {"artist": "A"})
        ]
        return
    # A file the run lists and did not store is a data error: the build does not land.
    assert (outcome, _assets(conn), _published(conn)) == ("failed", [], [])
    monkeypatch.setenv(corpus_writer.ENV_STRICT, "1")
    with pytest.raises(corpus_writer.SyncFailed, match="person_images/ann.png"):
        enrichment_rows.publish_after_run(tmp_path, "episode_note")


@pytest.mark.parametrize("registered", [True, False], ids=["registered", "never_registered"])
def test_an_image_a_refresh_turns_into_a_skip_is_deregistered_by_the_publish(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    registered: bool,
) -> None:
    """Database, 2026-12-02: a refresh that turns a person photo or an org logo into a skip lists
    ``{owner_kind, owner, role, "removed": true}``; the publish drops that row in its transaction
    and keeps the file. A removal naming no row is a no-op: the photo may never have been
    registered."""
    import logging

    _corpus(tmp_path)
    _imported(url, tmp_path)  # its KG names person:ann
    assets = tmp_path / "assets"
    (assets / "person_images").mkdir(parents=True)
    (assets / "person_images/ann.png").write_bytes(b"ann")
    monkeypatch.setenv(settings.ENV_ASSETS_ROOT, str(assets))
    monkeypatch.setenv(corpus_writer.ENV_STRICT, "1")
    path = tmp_path / _OUT
    path.parent.mkdir(parents=True, exist_ok=True)

    def publish(asset: dict[str, Any]) -> str:
        payload = _note(1)
        payload["assets"] = [asset]
        path.write_text(json.dumps(payload), encoding="utf-8")
        return enrichment_rows.publish_after_run(tmp_path, "episode_note")

    if registered:
        assert publish(_PHOTO) == "published"
        assert [a[3] for a in _assets(conn)] == ["person_images/ann.png"]
    before = _published_build(conn, "episode_note")
    removed = {k: _PHOTO[k] for k in ("owner_kind", "owner", "role")}
    with caplog.at_level(logging.INFO, logger=enrichment_rows.__name__):
        assert publish({**removed, "removed": True}) == "published"
    assert _assets(conn) == []
    assert _published_build(conn, "episode_note") not in (None, before)
    assert (assets / "person_images/ann.png").read_bytes() == b"ann"
    gone = 1 if registered else 0
    assert f"episode_note assets: 0 registered, {gone} removed" in caplog.text


def _theme_labels(conn: Connection) -> tuple[Any, list[str]]:  # noqa: F811
    build = conn.execute(
        text("SELECT build_id FROM corpus.cluster_builds WHERE state = 'published'")
    ).scalar_one_or_none()
    labels = conn.execute(
        text("SELECT label FROM corpus.clusters WHERE build_id = :b AND kind = 'theme'"),
        {"b": build},
    ).scalars()
    return build, sorted(labels)


@pytest.mark.parametrize("case", ["files_left", "dir_empty", "handed"])
def test_over_rows_the_groupings_come_only_from_the_runs_payload(
    over_rows: None,
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Database, 2026-12-02: a run over rows with no groupings payload publishes no cluster build,
    so the published one (every theme) stays; with one it publishes that. The groupings files left
    in the dir are never read (``files_left``: a build from them would be a new build), and an
    empty dir publishes no empty build either (``dir_empty``)."""
    from podcast_scraper.db import projections
    from podcast_scraper.db.importers.corpus_groupings import read_groupings, THEMES
    from tests.unit.podcast_scraper.db.test_db_import_enrich import _groupings

    monkeypatch.setattr(projections, "after_batch", lambda: "published")
    _corpus(tmp_path)
    _groupings(tmp_path)
    _imported(url, tmp_path)
    before = _theme_labels(conn)
    assert before[0] is not None and before[1] == ["ai"]
    envelope = json.loads((tmp_path / "enrichments/topic_theme_clusters.json").read_text())
    handed = case == "handed"
    payload = None
    if handed:
        payload = read_groupings(tmp_path)
        themes = json.loads(json.dumps(payload.payloads[THEMES]))
        themes["clusters"][0]["canonical_label"] = "ai, as the run handed it"
        payload.payloads[THEMES] = themes  # type: ignore[index]
    if case == "dir_empty":
        for relpath in ("search", "enrichments"):
            shutil.rmtree(tmp_path / relpath)
    handed_over = {"groupings": payload} if handed else {}
    run = enrichment_rows.RunOutputs(
        writes="topic_theme_clusters.json",
        envelopes={"enrichments/topic_theme_clusters.json": envelope},
        **handed_over,
    )
    outcome = enrichment_rows.publish_after_run(tmp_path, "topic_theme_clusters", run=run)
    assert outcome == "published"
    after = _theme_labels(conn)
    if handed:
        assert after[0] != before[0] and after[1] == ["ai, as the run handed it"]
    else:
        assert after == before


def test_a_groupings_publish_bumps_the_revision_once_as_its_last_write(
    over_rows: None,
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule 7, the bump last in the transaction (batch 3 item 43): prod, 2026-12-10, a revision
    bump waited 34.3 s on a groupings publish whose enrichments part had bumped first and then
    held the row through the cluster_members copy-forward (23.5 s)."""
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    from podcast_scraper.db.importers.corpus_groupings import read_groupings
    from tests.unit.podcast_scraper.db.test_db_import_enrich import _groupings

    _corpus(tmp_path)
    _groupings(tmp_path)
    _imported(url, tmp_path)
    envelope = json.loads((tmp_path / "enrichments/topic_theme_clusters.json").read_text())
    run = enrichment_rows.RunOutputs(
        writes="topic_theme_clusters.json",
        envelopes={"enrichments/topic_theme_clusters.json": envelope},
        groupings=read_groupings(tmp_path),
    )
    writes: list[str] = []

    def seen(_c: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        head = statement.lstrip().split(None, 1)[0].upper()
        if head in ("INSERT", "UPDATE", "DELETE", "WITH") and "job_leases" not in statement:
            writes.append(statement)

    event.listen(Engine, "before_cursor_execute", seen)
    try:
        assert enrichment_rows.publish_after_run(tmp_path, "topic_theme_clusters", run=run) == (
            "published"
        )
    finally:
        event.remove(Engine, "before_cursor_execute", seen)
    bumps = [n for n, s in enumerate(writes) if "corpus_revision" in s]
    assert any("cluster_members" in s for s in writes)
    assert bumps == [len(writes) - 1]


def test_the_seed_gives_an_item_with_neither_gi_nor_kg_its_fingerprint_and_it_stays_current(
    over_rows: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Database, 2026-12-02: the fingerprint of the empty input, so the item does not re-run every
    night."""
    from podcast_scraper.enrichment.paths import discover_episode_bundles

    _write_episode(tmp_path, _RUN, "0001 - One", _episode(), "Hello.\n")
    _episode_output(tmp_path, 1)
    _imported(url, tmp_path)
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        assert enrichment_rows.seed_enrichment_inputs(db) == enrichment_rows.InputsSeeded(
            {"episode_note": 1}, {}
        )
    engine.dispose()
    note = _OkEnricher(_manifest("episode_note", scope=EnricherScope.EPISODE, writes=_NOTE_WRITES))
    executor = _build_executor(tmp_path, enrichers=[note])
    [bundle] = discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
    assert _decide(executor, note, bundle) == (False, "inputs_unchanged")


class _ClusteringEnricher(_OkEnricher):
    """``topic_theme_clusters`` as Common's theme build will hand its groupings over (#126)."""

    def __init__(self, groupings: Any, storylines: dict[str, Any]) -> None:
        super().__init__(_manifest("topic_theme_clusters", scope=EnricherScope.CORPUS))
        self._groupings = groupings
        self._storylines = storylines

    async def enrich(self, **_kw: Any) -> EnricherResult:
        return EnricherResult(status="ok", data=self._storylines, groupings=self._groupings)


def test_over_rows_a_runs_groupings_reach_the_publish_through_its_result(
    over_rows: None,
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Database, 2026-12-02: the executor copies ``EnricherResult.groupings`` into the publish's
    ``RunOutputs``, so one cluster build is published from the run's groupings. The groupings and
    envelope files left in the dir are not read (a build from them would say "ai"), and the run
    writes no output there."""
    from podcast_scraper.db import projections
    from podcast_scraper.db.importers.corpus_groupings import read_groupings, THEMES
    from tests.unit.podcast_scraper.db.test_db_import_enrich import _groupings

    monkeypatch.setattr(projections, "after_batch", lambda: "published")
    _corpus(tmp_path)
    _groupings(tmp_path)
    _imported(url, tmp_path)
    before = _theme_labels(conn)
    handed = read_groupings(tmp_path)
    themes = json.loads(json.dumps(handed.payloads[THEMES]))
    themes["clusters"][0]["canonical_label"] = "ai, from the run"
    handed.payloads[THEMES] = themes  # type: ignore[index]
    storylines = json.loads((tmp_path / "enrichments/topic_theme_clusters.json").read_text())
    files = sorted(
        (p.relative_to(tmp_path), p.stat().st_mtime_ns) for p in tmp_path.rglob("*") if p.is_file()
    )

    executor = _build_executor(
        tmp_path, enrichers=[_ClusteringEnricher(handed, storylines["data"])]
    )
    assert asyncio.run(executor.run(episode_bundles=[])).status == "ok"

    after = _theme_labels(conn)
    assert after[0] != before[0] and after[1] == ["ai, from the run"]
    builds = "SELECT count(*) FROM corpus.cluster_builds WHERE build_id > :b"
    assert conn.execute(text(builds), {"b": before[0]}).scalar_one() == 1
    left = [
        (p.relative_to(tmp_path), p.stat().st_mtime_ns)
        for p in tmp_path.rglob("*")
        if p.is_file()
        and not str(p.relative_to(tmp_path)).startswith(".viewer")
        and p.name not in ("run.jsonl", "run_summary.json")
    ]
    assert sorted(left) == files


def _kinds(conn: Connection, build_id: Any, kinds: tuple[str, ...]) -> dict[str, Any]:  # noqa: F811
    """A build's groups of ``kinds`` (with their durable ids), their members and their id history,
    without the build id."""
    groups = conn.execute(
        text(
            "SELECT c.cluster_id, i.natural_id, c.kind, c.label, c.position, p.natural_id,"
            " c.member_count, c.anchor_entity_id, c.state, c.aliases, c.created_at,"
            " c.last_active_at, c.detail"
            " FROM corpus.clusters c JOIN corpus.cluster_ids i USING (cluster_id)"
            " LEFT JOIN corpus.cluster_ids p ON p.cluster_id = c.parent_id"
            " WHERE c.build_id = :b AND c.kind = ANY(:k) ORDER BY 2"
        ),
        {"b": build_id, "k": list(kinds)},
    ).all()
    members = conn.execute(
        text(
            "SELECT i.natural_id, m.entity_id, m.insight_id, m.strength, m.lift_to_cluster,"
            " m.is_anchor, m.position FROM corpus.cluster_members m"
            " JOIN corpus.clusters c USING (build_id, cluster_id)"
            " JOIN corpus.cluster_ids i USING (cluster_id)"
            " WHERE m.build_id = :b AND c.kind = ANY(:k) ORDER BY 1, 2, 3"
        ),
        {"b": build_id, "k": list(kinds)},
    ).all()
    prefixes = {"theme": "tc:", "storyline": "thc:", "super_theme": "sth:", "insight": "ic:"}
    history = [
        tuple(r)
        for r in conn.execute(
            text(
                "SELECT old_natural_id, new_natural_id, change FROM corpus.cluster_id_history"
                " WHERE build_id = :b ORDER BY 1"
            ),
            {"b": build_id},
        ).all()
        if any(r[0].startswith(prefixes[k]) for k in kinds)
    ]
    return {
        "groups": [tuple(r) for r in groups],
        "members": [tuple(r) for r in members],
        "history": history,
    }


_ALL_KINDS = ("theme", "storyline", "super_theme", "insight")


def _every_kind_published(
    url: str, root: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    from podcast_scraper.db import projections
    from tests.unit.podcast_scraper.db.test_db_import_enrich import _groupings, _json

    monkeypatch.setattr(projections, "after_batch", lambda: "published")
    _corpus(root)
    _groupings(root)
    _json(
        root,
        "search/insight_clusters.json",
        {
            "clusters": [
                {
                    "cluster_id": "ic:a-claim",
                    "canonical_insight": "A claim.",
                    "members": [{"insight_id": "insight:a", "similarity_to_centroid": 0.95}],
                }
            ]
        },
    )
    _imported(url, root)
    # The import refused the insight member (no insight row yet); with the row in, the files
    # publish again, so the published build has a member of every kind.
    from podcast_scraper.db.importers.corpus_groupings import publish_groupings, read_groupings

    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        db.execute(
            text(
                "INSERT INTO corpus.insights (natural_id, item_id, document_id, insight_type,"
                " rank, routing_tag, text_origin, text) SELECT 'insight:a', i.item_id,"
                " d.document_id, 'claim', 0, 'surface', 'authored', 'A claim.'"
                " FROM corpus.content_items i JOIN corpus.documents d USING (item_id) LIMIT 1"
            )
        )
        publish_groupings(db, read_groupings(root))
    engine.dispose()


def _payload(root: Path, relpaths: tuple[str, ...]) -> tuple[Any, str]:
    """The published files' documents of ``relpaths``, the first one's first group relabelled."""
    from podcast_scraper.db.importers.corpus_groupings import Groupings, read_groupings

    payloads = json.loads(json.dumps({r: read_groupings(root).payloads[r] for r in relpaths}))
    doc = payloads[relpaths[0]]
    groups = doc["data"]["clusters"] if "data" in doc else doc["clusters"]
    label = f"{groups[0].get('canonical_label') or groups[0].get('canonical_insight')}, recomputed"
    groups[0]["canonical_label" if "canonical_label" in groups[0] else "canonical_insight"] = label
    return Groupings(payloads=payloads), label


_THEMES = "search/topic_clusters.json"
_STORYLINES = "enrichments/topic_theme_clusters.json"
_INSIGHTS = "search/insight_clusters.json"
_PAYLOADS = [
    pytest.param((_THEMES,), ("theme",), id="themes"),
    pytest.param((_THEMES, _INSIGHTS), ("theme", "insight"), id="themes_and_insights"),
    pytest.param((_STORYLINES,), ("storyline", "super_theme"), id="storylines"),
]


@pytest.mark.parametrize("relpaths, recomputed", _PAYLOADS)
def test_over_rows_a_payload_carries_every_kind_it_did_not_recompute(
    over_rows: None,
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relpaths: tuple[str, ...],
    recomputed: tuple[str, ...],
) -> None:
    """Database, 2026-12-02: one cluster build holds every kind, and the steps that compute them
    run apart. A payload of some kinds publishes a build of those plus every other kind copied
    from the published build: groups under the same durable ids, members and id history."""
    _every_kind_published(url, tmp_path, monkeypatch)
    before = _theme_labels(conn)[0]
    carried = tuple(k for k in _ALL_KINDS if k not in recomputed)
    published = _kinds(conn, before, _ALL_KINDS)
    assert {g[2] for g in published["groups"]} == set(_ALL_KINDS)
    assert {m[0].split(":")[0] for m in published["members"]} == {"tc", "thc", "ic"}

    groupings, label = _payload(tmp_path, relpaths)
    envelope = json.loads((tmp_path / _STORYLINES).read_text())
    run = enrichment_rows.RunOutputs(
        writes="topic_theme_clusters.json", envelopes={_STORYLINES: envelope}, groupings=groupings
    )
    assert enrichment_rows.publish_after_run(tmp_path, "topic_theme_clusters", run=run) == (
        "published"
    )
    after = _theme_labels(conn)[0]
    assert after != before
    assert _kinds(conn, after, carried) == _kinds(conn, before, carried)
    assert label in [g[3] for g in _kinds(conn, after, recomputed)["groups"]]


def test_the_groupings_entry_point_waits_for_a_held_lease_then_publishes_carrying_the_rest(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Common's index stage publishes themes and insight clusters outside an enricher: under a
    held ``build:groupings`` lease it waits, then publishes one build with the storylines and
    super-themes carried over."""
    import threading
    import time

    from podcast_scraper.db.importers.corpus_groupings import publish_groupings_payload

    _every_kind_published(url, tmp_path, monkeypatch)
    before = _theme_labels(conn)[0]
    groupings, label = _payload(tmp_path, (_THEMES, _INSIGHTS))
    engine = create_engine(normalize_url(url))
    resource = leases.LeaseRequest(enrichment_rows.GROUPINGS_RESOURCE, leases.EXCLUSIVE)
    leases.acquire(engine, [resource], "another-publish")
    got: list[Any] = []
    stage = threading.Thread(
        target=lambda: got.append(
            publish_groupings_payload(engine, groupings, "index-stage", wait_s=30, poll_s=0.1)
        )
    )
    stage.start()
    time.sleep(1.0)
    assert stage.is_alive() and not got
    assert _theme_labels(conn)[0] == before
    leases.release(engine, "another-publish")
    stage.join(timeout=30)
    assert not stage.is_alive()
    after = _theme_labels(conn)[0]
    assert [w.build_id for w in got] == [after] and after != before
    carried = ("storyline", "super_theme")
    assert _kinds(conn, after, carried) == _kinds(conn, before, carried)
    assert label in [g[3] for g in _kinds(conn, after, ("theme", "insight"))["groups"]]
    assert conn.execute(text("SELECT count(*) FROM corpus.job_leases")).scalar_one() == 0
    with pytest.raises(leases.LeaseRefused):
        leases.acquire(engine, [resource], "another-publish")
        publish_groupings_payload(engine, groupings, "index-stage", wait_s=0.3, poll_s=0.1)
    leases.release(engine, "another-publish")
    engine.dispose()


def test_the_groupings_entry_point_returns_what_it_refused_with_the_build(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Common's db_sync counts ``OUTCOMES["refused"]`` from what the publish returns (Common's
    test_groupings_db_sync, files-era port): the fixture's themes hold a member ``topic:nowhere``
    the corpus has no row for, refused by name in each publish, and the build is still
    published."""
    from podcast_scraper.db.importers.corpus_groupings import publish_groupings_payload

    _every_kind_published(url, tmp_path, monkeypatch)
    groupings, _label = _payload(tmp_path, (_THEMES,))
    engine = create_engine(normalize_url(url))
    try:
        first = publish_groupings_payload(engine, groupings, "index-stage")
        second = publish_groupings_payload(engine, groupings, "index-stage")
    finally:
        engine.dispose()
    assert second.build_id == _theme_labels(conn)[0] != first.build_id
    for written in (first, second):
        assert [r for r in written.refused if "topic:nowhere" in r[1]] == [
            (_THEMES, "1 members name a topic the corpus has no row for, e.g. topic:nowhere")
        ]


@pytest.mark.parametrize("allowed", [False, True], ids=["refused", "allowed"])
def test_an_empty_theme_document_never_empties_the_published_themes_unless_allowed(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    allowed: bool,
) -> None:
    """Database, 2026-12-02: an empty theme document comes from a failure (an empty index, a
    reader that returned nothing); publishing it would wipe every theme. It raises, naming the
    document, and the published build stays, unless ``allow_empty_kinds`` names the kind."""
    from podcast_scraper.db.importers.corpus_groupings import (
        EmptiedKind,
        Groupings,
        publish_groupings_payload,
    )

    _every_kind_published(url, tmp_path, monkeypatch)
    before = _theme_labels(conn)
    empty = Groupings(payloads={_THEMES: {"clusters": []}})
    engine = create_engine(normalize_url(url))
    try:
        if not allowed:
            with pytest.raises(EmptiedKind, match="search/topic_clusters.json holds no theme"):
                publish_groupings_payload(engine, empty, "index-stage")
            assert _theme_labels(conn) == before
            return
        after = publish_groupings_payload(
            engine, empty, "index-stage", allow_empty_kinds=frozenset({"theme"})
        ).build_id
        assert after != before[0] and _theme_labels(conn) == (after, [])
        carried = ("storyline", "super_theme", "insight")
        assert _kinds(conn, after, carried) == _kinds(conn, before[0], carried)
    finally:
        assert conn.execute(text("SELECT count(*) FROM corpus.job_leases")).scalar_one() == 0
        engine.dispose()


def test_a_seed_taken_in_a_groupings_publish_that_fails_is_pending_again(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Database, 2026-12-02: a publish carrying ``seed_id`` takes the seed in its own
    transaction, so a publish that raises for another reason (here :class:`EmptiedKind`) leaves the
    seed pending and a failed nightly never consumes one."""
    from podcast_scraper.db import cluster_seeds
    from podcast_scraper.db.importers.corpus_groupings import (
        EmptiedKind,
        Groupings,
        publish_groupings,
    )

    _every_kind_published(url, tmp_path, monkeypatch)
    engine = create_engine(normalize_url(url))
    try:
        with engine.begin() as db:
            assert cluster_seeds.write_seed(db, "s-1", {"next_id": 7})
        with pytest.raises(EmptiedKind):
            with engine.begin() as db:
                publish_groupings(
                    db,
                    Groupings(payloads={_THEMES: {"clusters": []}}, seed_id="s-1"),
                    carry_over=True,
                )
        with engine.connect() as db:
            assert db.execute(
                text(
                    "SELECT seed_id, taken_at IS NULL, taken_build_id FROM"
                    " corpus.cluster_registry_seeds"
                )
            ).all() == [("s-1", True, None)]
    finally:
        engine.dispose()


@pytest.mark.parametrize("replace", [False, True], ids=["default", "replace"])
def test_a_reseed_after_the_kg_rows_change_keeps_the_old_map_unless_it_replaces_it(
    over_rows: None, url: str, conn: Connection, tmp_path: Path, replace: bool  # noqa: F811
) -> None:
    """Database, 2026-12-02: a cut-over retry after an earlier seed (0066 re-keys topic ids inside
    the KG the fingerprint hashes) re-seeds with ``replace``. The default leaves a map already
    written for the published build, so a real input change is never marked current."""
    from podcast_scraper.enrichment.paths import discover_episode_bundles
    from podcast_scraper.enrichment.staleness import item_input_fingerprint

    _corpus(tmp_path)
    _episode_output(tmp_path, 1)
    _imported(url, tmp_path)
    note = _OkEnricher(_manifest("episode_note", scope=EnricherScope.EPISODE, writes=_NOTE_WRITES))
    executor = _build_executor(tmp_path, enrichers=[note])
    [bundle] = discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
    assert bundle.item_id is not None
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        enrichment_rows.seed_enrichment_inputs(db)
    before = item_input_fingerprint(bundle.item_id)
    _write(
        url,
        "UPDATE corpus.item_nodes SET props = props || '{\"re_keyed\": true}' WHERE item_id = :i",
        i=bundle.item_id,
    )
    after = item_input_fingerprint(bundle.item_id)
    assert after != before

    with engine.begin() as db:
        seeded = enrichment_rows.seed_enrichment_inputs(db, replace=replace)
    engine.dispose()
    build = _published_build(conn, "episode_note")
    stored = _meta(conn, _INPUTS)
    assert stored["build_id"] == build
    if replace:
        assert seeded == enrichment_rows.InputsSeeded({"episode_note": 1}, {"episode_note": build})
        assert stored["fingerprints"]["ep-1"]["input_fingerprint"] == after
        assert _decide(executor, note, bundle) == (False, "inputs_unchanged")
    else:
        assert seeded == enrichment_rows.InputsSeeded({}, {})
        assert stored["fingerprints"]["ep-1"]["input_fingerprint"] == before
        assert _decide(executor, note, bundle) == (True, "inputs_changed")


def test_the_published_read_is_the_published_builds_map_and_episode_items_only(
    over_rows: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``rows_inputs.published``, the one read a staleness scan makes per enricher: the published
    build's version, its inputs map and the items it has an episode output for. A retired build's
    outputs, a corpus-scope output and an item with no output are not in it."""
    from podcast_scraper.enrichment import rows_inputs

    _corpus(tmp_path)
    for stem, episode_id in (("0002 - Two", "ep-2"), ("0003 - Three", "ep-3")):
        _write_episode(
            tmp_path,
            _RUN,
            stem,
            _episode(episode_id=episode_id, guid=f"guid-{episode_id[-1]}"),
            "Hi.\n",
        )
    _imported(url, tmp_path)
    both = _run((_OUT, _note(7, "fp-7")), (_OUT_2, _note_2(8, "fp-8")))
    assert enrichment_rows.publish_after_run(tmp_path, "episode_note", run=both) == "published"
    build = _published_build(conn, "episode_note")
    # A retired build with an output for ep-3, and a corpus-scope output beside the episode ones.
    _write(
        url,
        "WITH b AS (INSERT INTO corpus.enrichment_builds (enricher_id, enricher_version, state)"
        " VALUES ('episode_note', '0.9.0', 'retired') RETURNING build_id)"
        " INSERT INTO corpus.enrichment_outputs (build_id, enricher_id, scope, item_id, output)"
        " SELECT b.build_id, 'episode_note', 'episode', c.item_id, '{}'::jsonb"
        " FROM b, corpus.content_items c WHERE c.natural_id = 'ep-3'",
    )
    _write(
        url,
        "INSERT INTO corpus.enrichment_outputs (build_id, enricher_id, scope, item_id, output)"
        " VALUES (:b, 'episode_note', 'corpus', NULL, '{}'::jsonb)",
        b=build,
    )
    items: dict[str, int] = dict(
        conn.execute(
            text(
                "SELECT natural_id, item_id FROM corpus.content_items WHERE natural_id LIKE 'ep-%'"
            )
        ).all()
    )

    found = rows_inputs.published("episode_note")
    assert (found.build_id, found.enricher_version) == (build, "1.0.0")
    assert found.inputs == {
        "build_id": build,
        "fingerprints": {
            "ep-1": {**_ENTRY, "input_fingerprint": "fp-7"},
            "ep-2": {**_ENTRY, "input_fingerprint": "fp-8"},
        },
    }
    assert found.with_output == {items["ep-1"]: "ep-1", items["ep-2"]: "ep-2"}
    assert found.envelope(items["ep-3"]) is None
    assert found.recorded(items["ep-2"]) == {**_ENTRY, "input_fingerprint": "fp-8"}

    # A map that names another build is no map for the published one.
    _write(
        url,
        "UPDATE corpus.corpus_meta SET value = jsonb_set(value, '{build_id}', '0') WHERE key = :k",
        k=_INPUTS,
    )
    assert rows_inputs.published("episode_note").inputs is None
    _write(
        url, "UPDATE corpus.enrichment_builds SET state = 'retired' WHERE build_id = :b", b=build
    )
    assert rows_inputs.published("episode_note") == rows_inputs.Published(None)
