"""The pipeline's source and item rows, transcript documents and segments in the corpus database
(db.corpus_writer)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import pytest
from sqlalchemy import and_, create_engine, func, insert, select, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import corpus_writer, engines, leases
from podcast_scraper.db.corpus_rows import item_row, source_natural_id, source_row, source_row_for
from podcast_scraper.db.corpus_writer import (
    DOCUMENT_VERSIONS,
    ENV_STRICT,
    OUTCOMES,
    RETRANSCRIBED,
    sync_documents,
    sync_episode,
    SyncFailed,
)
from podcast_scraper.db.importers.corpus_documents import (
    DocumentRefused,
    joined_body,
    transcript_files,
    TranscriptFile,
)
from podcast_scraper.db.schema import (
    cluster_builds,
    cluster_ids,
    cluster_members,
    clusters,
    corpus_metadata,
    corpus_revision,
    documents,
    evidence,
    insight_support,
    insights,
    search_chunks,
    segments,
    sources,
)
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, ENV_SERVED_FROM_ROWS, normalize_url
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, conn, url  # noqa: F401

BASE = "0001 - An episode_abc"


def _write(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_bytes(body.encode("utf-8"))
    return path


def _files(directory: Path) -> list[TranscriptFile]:
    return transcript_files(directory, BASE, "en")


def _versions(db: Connection, item: int, variant: str = "raw") -> list[tuple]:
    rows = db.execute(
        text(
            "SELECT version, change_kind, supersedes_id IS NOT NULL FROM corpus.documents"
            " WHERE item_id = :i AND variant = :v ORDER BY version"
        ),
        {"i": item, "v": variant},
    ).all()
    return [tuple(row) for row in rows]


def test_a_first_sync_writes_version_one_and_its_segments(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    body = "Welcome back.\r\nToday, trails.\n"
    _write(tmp_path, BASE + ".txt", body)
    item = _item(conn, _source(conn))
    [synced] = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert (synced.variant, synced.version, synced.segments, synced.written) == ("raw", 1, 2, True)
    assert joined_body(conn, item, synced.document_id) == body
    assert _versions(conn, item) == [(1, "created", False)]
    conn.rollback()


def _retire(db: Connection, item: int, variant: str = "cleaned", kind: str = "transcript") -> None:
    """The marker a migration leaves (0084): the item's (kind, variant) is not written again."""
    migration = db.execute(
        text(
            "INSERT INTO corpus.corpus_migrations (natural_id, status) VALUES "
            "('0084_t', 'applied') ON CONFLICT (natural_id) DO UPDATE SET status = 'applied' "
            "RETURNING migration_id"
        )
    ).scalar_one()
    db.execute(
        text(
            "INSERT INTO corpus.documents_retired (item_id, kind, variant, migration_id) "
            "VALUES (:i, :k, :v, :m)"
        ),
        {"i": item, "k": kind, "v": variant, "m": migration},
    )


def test_a_retired_variant_is_not_written_and_the_item_s_other_documents_are(
    conn: Connection, tmp_path: Path, caplog: pytest.LogCaptureFixture  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "Raw one.\nRaw two.\n")
    _write(tmp_path, BASE + ".cleaned.txt", "Cleaned one.\n")
    _write(tmp_path, BASE + ".adfree.txt", "Adfree one.\n")
    item = _item(conn, _source(conn))
    _retire(conn, item)
    OUTCOMES.clear()
    with caplog.at_level("WARNING", logger=corpus_writer.__name__):
        synced = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert sorted((d.variant, d.written) for d in synced) == [("adfree", True), ("raw", True)]
    assert _versions(conn, item, "cleaned") == []
    assert OUTCOMES["retired_document"] == 1
    [message] = [r.getMessage() for r in caplog.records if "retired" in r.getMessage()]
    assert f"item {item}" in message and "transcript" in message and "cleaned" in message
    conn.rollback()


def test_a_retired_variant_stays_out_whatever_the_file_holds_and_another_item_is_free(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".cleaned.txt", "Cleaned one.\n")
    source = _source(conn)
    retired, free = _item(conn, source, "1"), _item(conn, source, "2")
    _retire(conn, retired)
    _retire(conn, free, variant="adfree")
    assert sync_documents(conn, retired, _files(tmp_path), change_kind=RETRANSCRIBED) == []
    [kept] = sync_documents(conn, free, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert (kept.variant, kept.written) == ("cleaned", True)
    _write(tmp_path, BASE + ".cleaned.txt", "A later body.\n")
    assert sync_documents(conn, retired, _files(tmp_path), change_kind=RETRANSCRIBED) == []
    assert _versions(conn, retired, "cleaned") == []
    conn.rollback()


def test_a_news_item_with_a_cleaned_file_writes_both_while_another_item_is_retired(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Spot check 1: the marker of one item does not touch a news item's article documents."""
    from podcast_scraper.db.corpus_writer import UPDATED

    _write(tmp_path, BASE + ".txt", "Article one.\n\nArticle two.\n")
    _write(tmp_path, BASE + ".cleaned.txt", "Article.\n")
    source = _source(conn)
    other, news = _item(conn, source, "1"), _item(conn, source, "2")
    _retire(conn, other)
    OUTCOMES.clear()
    synced = sync_documents(conn, news, _files(tmp_path), change_kind=UPDATED, kind="article")
    assert sorted((d.variant, d.written) for d in synced) == [("cleaned", True), ("raw", True)]
    assert OUTCOMES["retired_document"] == 0
    conn.rollback()


def test_a_transcript_marker_does_not_block_the_article_series_of_the_same_variant(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Spot check 2: the marker's key holds the kind, so (transcript, cleaned) is not
    (article, cleaned)."""
    from podcast_scraper.db.corpus_writer import UPDATED

    _write(tmp_path, BASE + ".cleaned.txt", "Article.\n")
    item = _item(conn, _source(conn))
    _retire(conn, item)
    OUTCOMES.clear()
    [synced] = sync_documents(conn, item, _files(tmp_path), change_kind=UPDATED, kind="article")
    assert (synced.variant, synced.written) == ("cleaned", True)
    assert OUTCOMES["retired_document"] == 0
    conn.rollback()


def test_a_new_raw_body_of_a_listed_item_is_written_and_its_cleaned_file_is_skipped(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Spot check 3: one raw document written (a new body), the cleaned file skipped and counted."""
    raw = _write(tmp_path, BASE + ".txt", "First body.\n")
    item = _item(conn, _source(conn))
    sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    _retire(conn, item)
    raw.write_bytes(b"Second body.\n")
    _write(tmp_path, BASE + ".cleaned.txt", "Cleaned.\n")
    OUTCOMES.clear()
    synced = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert [(d.variant, d.written) for d in synced] == [("raw", True)]
    assert OUTCOMES["retired_document"] == 1
    assert _versions(conn, item, "cleaned") == []
    conn.rollback()


def test_a_retired_document_is_logged_counted_and_never_raised_through_the_episode_sync(
    pipeline_db: None,
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Under the strict setting too: a refused document does not fail the episode or defer it."""
    transcript = _write(tmp_path, BASE + ".txt", "Raw one.\n")
    meta = _metadata(tmp_path, "item:z")
    assert sync_episode(meta, transcript) == "written"
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        item = db.execute(
            text("SELECT item_id FROM corpus.content_items WHERE natural_id = 'item:z'")
        ).scalar_one()
        _retire(db, item)
    engine.dispose()
    _write(tmp_path, BASE + ".cleaned.txt", "Cleaned one.\n")
    monkeypatch.setenv(ENV_STRICT, "1")
    OUTCOMES.clear()
    stamp = "SELECT updated_at FROM corpus.content_items WHERE item_id = :i"
    revision = "SELECT revision FROM corpus.corpus_revision"
    before = (
        conn.execute(text(stamp), {"i": item}).scalar_one(),
        conn.execute(text(revision)).one(),
    )
    with caplog.at_level("WARNING", logger=corpus_writer.__name__):
        assert sync_episode(meta, transcript) == "unchanged"
    # The refusal itself writes nothing: no stamp, no revision bump (sync_documents stamps only
    # for a document it wrote, bump_revision looks for a write of this transaction).
    after = (
        conn.execute(text(stamp), {"i": item}).scalar_one(),
        conn.execute(text(revision)).one(),
    )
    assert after == before
    assert OUTCOMES["retired_document"] == 1 and OUTCOMES["unchanged"] == 1
    assert corpus_writer._DEFERRED == {}
    assert any("retired" in r.getMessage() for r in caplog.records)
    assert _versions(conn, item, "cleaned") == []


def test_a_retired_variant_does_not_pair_the_ad_map_with_another_document(
    pipeline_db: None,
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
) -> None:
    """Files and documents are paired by position (``write_modules``): raw, cleaned (retired) and
    adfree files give two documents, and the ad map must stay with the adfree one."""
    transcript = _write(tmp_path, BASE + ".txt", "Raw one.\n")
    meta = _metadata(tmp_path, "item:p")
    assert sync_episode(meta, transcript) == "written"
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        item = db.execute(
            text("SELECT item_id FROM corpus.content_items WHERE natural_id = 'item:p'")
        ).scalar_one()
        _retire(db, item)
    engine.dispose()
    _write(tmp_path, BASE + ".cleaned.txt", "Cleaned one.\n")
    _write(tmp_path, BASE + ".adfree.txt", "Free one.\n")
    (tmp_path / (BASE + ".adfree.admap.json")).write_text('{"cuts": [[0, 1]]}', encoding="utf-8")
    assert sync_episode(meta, transcript) == "written"
    adfree = conn.execute(
        text("SELECT document_id FROM corpus.documents WHERE item_id = :i AND variant = 'adfree'"),
        {"i": item},
    ).scalar_one()
    assert conn.execute(
        text("SELECT document_id FROM corpus.podcast_ad_maps WHERE item_id = :i"), {"i": item}
    ).all() == [(adfree,)]
    assert _versions(conn, item, "cleaned") == []


def test_a_synced_segment_stores_its_speaker_fields_as_the_importer_does(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "Maya: Hello.\nLiam: Hi.\n")
    (tmp_path / (BASE + ".segments.json")).write_text(
        json.dumps(
            [
                {
                    "text": "Hello.",
                    "speaker_label": "Maya",
                    "speaker_role": "host",
                    "speaker": "SPEAKER_00",
                },
                {"text": "Hi.", "speaker_label": "Liam", "voice_type": "unidentified"},
            ]
        ),
        encoding="utf-8",
    )
    item = _item(conn, _source(conn))
    [synced] = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    rows = conn.execute(
        text(
            "SELECT text, speaker_label, voice_type, speaker_role, voice_id, source_segment_id"
            " FROM corpus.segments WHERE document_id = :d ORDER BY seq"
        ),
        {"d": synced.document_id},
    ).all()
    assert rows == [
        ("Maya: Hello.", "Maya", None, "host", "SPEAKER_00", "0"),
        ("\nLiam: Hi.\n", "Liam", "unidentified", None, None, "1"),
    ]
    conn.rollback()


def test_the_same_body_writes_nothing(conn: Connection, tmp_path: Path) -> None:  # noqa: F811
    _write(tmp_path, BASE + ".txt", "One line.\n")
    item = _item(conn, _source(conn))
    first = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    again = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert [d.written for d in again] == [False]
    assert again[0].document_id == first[0].document_id
    assert _versions(conn, item) == [(1, "created", False)]
    conn.rollback()


def _cut_from(conn: Connection, item: int, document_id: int) -> dict:  # noqa: F811
    """How many rows of each table that is cut from a body point at the document."""
    counts = {}
    for table in (segments, search_chunks, insights, evidence):
        counts[table.name] = conn.execute(
            select(func.count()).where(
                and_(table.c.item_id == item, table.c.document_id == document_id)
            )
        ).scalar_one()
    return counts


def _rows_on(conn: Connection, item: int, document_id: int) -> None:  # noqa: F811
    span = {"start_seq": 0, "start_offset": 0, "end_seq": 0, "end_offset": 3}
    conn.execute(
        insert(search_chunks).values(
            natural_id="chunk:s:0", item_id=item, document_id=document_id, **span
        )
    )
    conn.execute(
        insert(insights).values(
            natural_id="insight:a",
            item_id=item,
            document_id=document_id,
            insight_type="claim",
            rank=0,
            routing_tag="surface",
            text_origin="authored",
            text="Old.",
        )
    )
    conn.execute(
        insert(evidence).values(
            natural_id="quote:a", item_id=item, document_id=document_id, text="Old", **span
        )
    )


def test_a_podcasts_new_body_replaces_its_document_and_everything_cut_from_the_old_one(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The operator, 2026-11-29: a podcast keeps no versions. The same row takes the new body and
    its segments; the chunks and evidence that pointed into the old body are gone. Its insights
    are left to the GI sync, which rewrites them keeping their ids."""
    _write(tmp_path, BASE + ".txt", "Old words.\n")
    item = _item(conn, _source(conn))
    [old] = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    _rows_on(conn, item, old.document_id)
    _write(tmp_path, BASE + ".txt", "New words.\nAnd more.\n")
    [new] = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert (new.document_id, new.version, new.written, new.replaced) == (
        old.document_id,
        2,
        True,
        True,
    )
    assert _versions(conn, item) == [(2, "retranscribed", False)]
    assert joined_body(conn, item, new.document_id) == "New words.\nAnd more.\n"
    assert _cut_from(conn, item, new.document_id) == {
        "segments": new.segments,
        "search_chunks": 0,
        "insights": 1,
        "evidence": 0,
    }
    conn.rollback()


def test_a_replace_keeps_the_items_insights_in_the_published_insight_cluster(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """database's review of #2689: ``cluster_members.insight_id`` cascades, so a replace that
    deleted the insights dropped them from the published build, which never got them back. The
    evidence goes (its char ranges name the old body), and its support rows with it."""
    _write(tmp_path, BASE + ".txt", "Old words.\n")
    item = _item(conn, _source(conn))
    [old] = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    _rows_on(conn, item, old.document_id)
    insight = conn.execute(
        select(insights.c.insight_id).where(insights.c.natural_id == "insight:a")
    ).scalar_one()
    quote = conn.execute(
        select(evidence.c.evidence_id).where(evidence.c.natural_id == "quote:a")
    ).scalar_one()
    conn.execute(insert(insight_support).values(insight_id=insight, evidence_id=quote, ord=0))
    build = conn.execute(
        insert(cluster_builds)
        .values(rule_version="t", state="published")
        .returning(cluster_builds.c.build_id)
    ).scalar_one()
    cluster = conn.execute(
        insert(cluster_ids)
        .values(kind="insight", natural_id="ic:t")
        .returning(cluster_ids.c.cluster_id)
    ).scalar_one()
    conn.execute(
        insert(clusters).values(
            position=0, build_id=build, cluster_id=cluster, kind="insight", label="t"
        )
    )
    conn.execute(
        insert(cluster_members).values(build_id=build, cluster_id=cluster, insight_id=insight)
    )
    _write(tmp_path, BASE + ".txt", "New words.\n")
    [new] = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert new.replaced
    members = conn.execute(
        select(cluster_members.c.insight_id).where(cluster_members.c.build_id == build)
    ).scalars()
    assert list(members) == [insight]
    kept = conn.execute(select(insights.c.insight_id).where(insights.c.item_id == item)).scalars()
    assert list(kept) == [insight]
    assert _cut_from(conn, item, new.document_id)["evidence"] == 0
    support = conn.execute(select(func.count()).select_from(insight_support)).scalar_one()
    assert support == 0
    conn.rollback()


def test_a_content_type_with_no_version_policy_is_refused(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "Words.\n")
    # The content-type CHECK allows only types with a policy, so the policy loses one instead.
    monkeypatch.setattr(corpus_writer, "DOCUMENT_VERSIONS", {"podcast_episode": False})
    item = _item(conn, _source(conn), content_type="news_article")
    with pytest.raises(DocumentRefused, match="states no document version policy"):
        sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    conn.rollback()


def _chained(db: Connection, item: int, version: int, supersedes: int, body: str) -> int:
    document_id = db.execute(
        text(
            "INSERT INTO corpus.documents (item_id, kind, variant, version, supersedes_id,"
            " change_kind, body_sha256) VALUES (:i, 'transcript', 'raw', :v, :s,"
            " 'retranscribed', :h) RETURNING document_id"
        ),
        {
            "i": item,
            "v": version,
            "s": supersedes,
            "h": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        },
    ).scalar_one()
    db.execute(
        text(
            "INSERT INTO corpus.segments (item_id, document_id, seq, text) VALUES (:i, :d, 0, :t)"
        ),
        {"i": item, "d": document_id, "t": body},
    )
    return int(document_id)


def test_a_sync_compares_and_supersedes_the_document_nothing_supersedes_not_the_highest_version(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Version 2 supersedes version 3, which supersedes version 1: version 2 is served. A news item,
    since news keeps versions; a podcast's one document is replaced in place."""
    _write(tmp_path, BASE + ".txt", "Old words.\n")
    item = _item(conn, _source(conn), content_type="news_article")
    [first] = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    served = _chained(conn, item, 2, _chained(conn, item, 3, first.document_id, "Other.\n"), "B.\n")
    _write(tmp_path, BASE + ".txt", "B.\n")
    [same] = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert (same.document_id, same.version, same.written) == (served, 2, False)
    _write(tmp_path, BASE + ".txt", "C.\n")
    [new] = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert (new.version, new.written) == (4, True)
    assert (
        conn.execute(
            select(documents.c.supersedes_id).where(documents.c.document_id == new.document_id)
        ).scalar_one()
        == served
    )
    conn.rollback()


def test_an_unknown_cause_is_refused(conn: Connection, tmp_path: Path) -> None:  # noqa: F811
    _write(tmp_path, BASE + ".txt", "x\n")
    with pytest.raises(ValueError, match="change_kind"):
        sync_documents(conn, 1, _files(tmp_path), change_kind="created")


FEED = "sha256:" + "ab" * 32


def _doc(episode_id: str = "item:1", **episode: object) -> dict:
    return {
        "feed": {"feed_id": FEED, "title": "A show", "language": "en"},
        "episode": {
            "episode_id": episode_id,
            "title": "E",
            "language": "en",
            "published_date": "2026-11-20T08:00:00+00:00",
            **episode,
        },
    }


def _metadata(directory: Path, episode_id: str = "item:1", doc: dict | None = None) -> Path:
    path = directory / f"{episode_id.replace(':', '_')}.metadata.json"
    path.write_text(json.dumps(doc or _doc(episode_id)), encoding="utf-8")
    return path


def _empty_corpus(url: str) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        for table in reversed(corpus_metadata.sorted_tables):
            # The writer bumps the revision (#2617): reset it, or a later test in this
            # worker's database reads another test's count.
            if table is corpus_revision:
                db.execute(corpus_revision.update().values(revision=0))
            else:
                db.execute(table.delete())
    engine.dispose()


@pytest.fixture
def pipeline_db(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:  # noqa: F811
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    engines.reset_engines()
    OUTCOMES.clear()
    corpus_writer.UNPLACED.clear()
    corpus_writer._DEFERRED.clear()
    yield
    corpus_writer._DEFERRED.clear()
    engines.reset_engines()
    _empty_corpus(url)


@pytest.fixture
def corpus_held(url: str) -> Iterator[Callable[[], object]]:  # noqa: F811
    """Hold ``corpus`` exclusive as another job would; call the yielded function to release."""
    other = create_engine(normalize_url(url))
    leases.acquire(other, [leases.LeaseRequest(leases.CORPUS, leases.EXCLUSIVE)], "migrate:t")
    yield lambda: leases.release(other, "migrate:t")
    leases.release(other, "migrate:t")
    other.dispose()


def test_a_refused_episode_is_retried_when_the_run_ends(
    pipeline_db: None,
    corpus_held: Callable[[], object],
    conn: Connection,  # noqa: F811
    tmp_path: Path,
) -> None:
    transcript = _write(tmp_path, BASE + ".txt", "Hello.\\n")
    assert sync_episode(_metadata(tmp_path, "item:r"), transcript) == "lease_refused"
    corpus_held()
    assert corpus_writer.flush_deferred(str(tmp_path)) == 0
    assert _row(conn, "content_items", "item:r")["has_transcript"] is True
    assert not (tmp_path / corpus_writer.DEFERRED_FILE).exists()
    assert corpus_writer._DEFERRED == {}


def test_a_still_refused_episode_is_kept_and_a_later_run_syncs_it(
    pipeline_db: None,
    corpus_held: Callable[[], object],
    conn: Connection,  # noqa: F811
    tmp_path: Path,
) -> None:
    run = tmp_path / "run_1"
    run.mkdir()
    meta = _metadata(run, "item:k")
    assert sync_episode(meta, None) == "lease_refused"
    assert corpus_writer.flush_deferred(str(run)) == 1
    kept = [
        json.loads(line) for line in (run / corpus_writer.DEFERRED_FILE).read_text().splitlines()
    ]
    assert kept == [
        {"metadata": str(meta), "transcript": None, "change_kind": RETRANSCRIBED, "written": []}
    ]
    assert corpus_writer.retry_deferred(str(tmp_path)) == 1
    corpus_held()
    assert corpus_writer.retry_deferred(str(tmp_path)) == 0
    assert not (run / corpus_writer.DEFERRED_FILE).exists()
    assert _row(conn, "content_items", "item:k")["served"] == 1


def test_a_strict_refusal_is_kept_for_the_retry_too(
    pipeline_db: None,
    corpus_held: Callable[[], object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_STRICT, "1")
    with pytest.raises(SyncFailed, match="lease_refused"):
        sync_episode(_metadata(tmp_path, "item:s"), None)
    assert corpus_writer.flush_deferred(str(tmp_path)) == 1


def test_the_runs_retry_hook_never_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.workflow import orchestration

    def boom(_directory: str, **_kw: object) -> int:
        raise RuntimeError("database gone")

    monkeypatch.setattr(corpus_writer, "flush_deferred", boom)
    orchestration._corpus_deferred("flush_deferred", "/out/run")
    orchestration._corpus_deferred("retry_deferred", None)


def test_a_run_that_raises_flushes_without_retrying(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.workflow import orchestration

    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        corpus_writer, "flush_deferred", lambda directory, **kw: calls.append((directory, kw))
    )
    orchestration._corpus_deferred("flush_deferred", "/out/run", retry=False)
    assert calls == [("/out/run", {"retry": False})]


def _row(db: Connection, table: str, natural_id: str) -> dict:
    found = corpus_metadata.tables[f"corpus.{table}"]
    rows = db.execute(select(found).where(found.c.natural_id == natural_id)).mappings()
    return dict(rows.one())


def _source_of(doc: dict) -> str:
    return str(source_row(doc)["natural_id"])


def test_with_no_database_configured_nothing_happens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    transcript = _write(tmp_path, BASE + ".txt", "x\n")
    assert sync_episode(_metadata(tmp_path), transcript) == "not_configured"


def test_a_sync_writes_the_source_and_item_rows_then_its_documents(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    transcript = _write(tmp_path, BASE + ".txt", "Hello.\n")
    meta = _metadata(tmp_path, "item:w1")
    assert sync_episode(meta, transcript) == "written"
    doc = _doc("item:w1")
    source = _row(conn, "sources", _source_of(doc))
    item = _row(conn, "content_items", "item:w1")
    for column, value in source_row(doc).items():
        assert source[column] == value, column
    for column, value in item_row(doc, has_bridge=False).items():
        assert item[column] == value, column
    assert item["source_id"] == source["source_id"]
    assert _versions(conn, item["item_id"]) == [(1, "created", False)]
    conn.rollback()
    assert sync_episode(meta, transcript) == "unchanged"
    again = _row(conn, "content_items", "item:w1")
    assert (again["updated_at"], again["item_id"]) == (item["updated_at"], item["item_id"])
    held = conn.execute(text("SELECT count(*) FROM corpus.job_leases")).scalar_one()
    assert held == 0


def test_the_nightlys_new_episode_of_a_public_show_is_public_at_once(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """RFC-138 (database, 2026-12-11): once corpus_0034 has set an existing show public, the next
    episode the nightly writes takes the show's audience, not the column's ``review``, and the
    public sees it."""
    from podcast_scraper.db import graph
    from podcast_scraper.db.viewer import Viewer

    first = _write(tmp_path, BASE + ".txt", "Hello.\n")
    assert sync_episode(_metadata(tmp_path, "item:p1"), first) == "written"
    source = _row(conn, "sources", _source_of(_doc("item:p1")))
    conn.execute(
        text("UPDATE corpus.sources SET audience = 'public' WHERE source_id = :s"),
        {"s": source["source_id"]},
    )
    conn.commit()
    (tmp_path / "p2").mkdir()
    second = _write(tmp_path / "p2", BASE + ".txt", "Again.\n")
    assert sync_episode(_metadata(tmp_path / "p2", "item:p2"), second) == "written"
    item = _row(conn, "content_items", "item:p2")
    c = corpus_metadata.tables["corpus.content_items"]
    public = set(conn.execute(select(c.c.item_id).where(graph._served(c, Viewer.PUBLIC))).scalars())
    assert (item["audience"], item["item_id"] in public) == ("public", True)
    conn.rollback()


def test_a_changed_item_overwrites_its_row(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    transcript = _write(tmp_path, BASE + ".txt", "Hello.\n")
    sync_episode(_metadata(tmp_path, "item:c"), transcript)
    renamed = _doc("item:c", title="Renamed", duration_seconds=60)
    assert sync_episode(_metadata(tmp_path, "item:c", renamed), transcript) == "unchanged"
    item = _row(conn, "content_items", "item:c")
    assert (item["title"], item["duration_s"]) == ("Renamed", 60)


def _revision(db: Connection) -> int:
    db.rollback()
    return int(db.execute(select(corpus_revision.c.revision)).scalar_one())


def test_a_sync_that_writes_the_item_row_bumps_the_revision_and_an_unchanged_one_does_not(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    # The catalog's token reads the revision: a sync that started before another committed and
    # commits after it carries an older now() as updated_at, so the newest updated_at alone
    # would not move (#2614).
    transcript = _write(tmp_path, BASE + ".txt", "Hello.\n")
    start = _revision(conn)
    sync_episode(_metadata(tmp_path, "item:v"), transcript)
    assert _revision(conn) == start + 1
    sync_episode(_metadata(tmp_path, "item:v"), transcript)
    assert _revision(conn) == start + 1
    renamed = _doc("item:v", title="Renamed")
    sync_episode(_metadata(tmp_path, "item:v", renamed), transcript)
    assert _revision(conn) == start + 2


def test_a_new_transcript_version_bumps_the_revision_and_stamps_the_item(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    # DECISIONS rule 7: every content write, not only the item row's; the graph keys on it. Plan
    # row 46: the document writer stamps the item's updated_at, with its metadata unchanged.
    meta = _metadata(tmp_path, "item:t")
    sync_episode(meta, _write(tmp_path, BASE + ".txt", "Hello.\n"))
    before = _row(conn, "content_items", "item:t")["updated_at"]
    start = _revision(conn)
    assert sync_episode(meta, _write(tmp_path, BASE + ".txt", "Hello again.\n")) == "replaced"
    assert _row(conn, "content_items", "item:t")["updated_at"] > before
    assert _revision(conn) == start + 1


def test_a_flag_only_change_bumps_the_revision(
    pipeline_db: None,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The flags are the item row's own columns, written by write_flags after the item row: a
    # change in them alone (the item's metadata unchanged) is content, so the revision moves.
    meta = _corpus_episode(tmp_path)
    sync_episode(meta, None)
    start = _revision(conn)
    sync_episode(meta, None)
    assert _revision(conn) == start
    monkeypatch.setattr(
        corpus_writer,
        "item_flags",
        lambda *args: {"has_gi": True, "has_kg": False, "has_moments": True},
    )
    sync_episode(meta, None)
    assert _row(conn, "content_items", "item:c")["has_moments"] is True
    assert _revision(conn) == start + 1


def test_write_flags_returns_whether_it_changed_a_flag(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meta = _corpus_episode(tmp_path)
    sync_episode(meta, None)
    rel = "feeds/show/run_20261101-000000/metadata/item_c.metadata.json"
    item_id = _row(conn, "content_items", "item:c")["item_id"]
    item = item_row(_doc("item:c"), metadata_relpath=rel)
    assert corpus_writer.write_flags(conn, tmp_path, rel, item_id, item) is False
    shown = {"has_gi": False, "has_kg": False, "has_moments": True}
    monkeypatch.setattr(corpus_writer, "item_flags", lambda *args: shown)
    assert corpus_writer.write_flags(conn, tmp_path, rel, item_id, item) is True
    assert corpus_writer.write_flags(conn, tmp_path, rel, item_id, item) is False
    # The catalog shows no row for an unusable episode: its moments flag is cleared.
    monkeypatch.setattr(corpus_writer, "item_flags", lambda *args: None)
    assert corpus_writer.write_flags(conn, tmp_path, rel, item_id, item) is True
    conn.rollback()


def test_a_newer_served_item_decides_the_source_and_an_older_one_fills_only_nulls(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    missing = tmp_path / "none" / "x.txt"
    old = _doc("item:old", published_date="2026-01-01T00:00:00+00:00")
    old["feed"].update(title="Old name", category="Science")
    sync_episode(_metadata(tmp_path, "item:old", old), missing)
    new = _doc("item:new", published_date="2026-11-01T00:00:00+00:00")
    new["feed"]["title"] = "New name"
    sync_episode(_metadata(tmp_path, "item:new", new), missing)
    older = _doc("item:older", published_date="2025-01-01T00:00:00+00:00")
    older["feed"].update(title="Oldest name", licence={"status": "declared"})
    sync_episode(_metadata(tmp_path, "item:older", older), missing)
    source = _row(conn, "sources", _source_of(new))
    assert (source["title"], source["category"]) == ("New name", "Science")
    assert json.loads(source["licence"]) == {"status": "declared"}
    assert OUTCOMES["no_files"] == 3


def test_equal_instants_go_to_the_greater_natural_id_whatever_the_order(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    missing = tmp_path / "none" / "x.txt"
    for episode_id in ("item:b", "item:a"):
        doc = _doc(episode_id)
        doc["feed"]["title"] = f"Title {episode_id}"
        sync_episode(_metadata(tmp_path, episode_id, doc), missing)
    assert _row(conn, "sources", _source_of(_doc()))["title"] == "Title item:b"


def test_an_item_not_served_changes_nothing_on_its_source(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    missing = tmp_path / "none" / "x.txt"
    sync_episode(_metadata(tmp_path, "item:1"), missing)
    unusable = _doc("item:2", published_date="2026-11-25T00:00:00+00:00")
    unusable["feed"].update(title="Unserved name", category="Comedy")
    unusable["episode"]["unusable"] = True
    sync_episode(_metadata(tmp_path, "item:2", unusable), missing)
    source = _row(conn, "sources", _source_of(unusable))
    assert (source["title"], source["category"]) == ("A show", None)
    assert _row(conn, "content_items", "item:2")["served"] == 0


def _dated(episode_id: str, day: str, **feed: object) -> dict:
    doc = _doc(episode_id, published_date=f"{day}T00:00:00+00:00")
    doc["feed"].update(feed)
    return doc


@pytest.mark.parametrize("order", ["abc", "acb", "bac", "bca", "cab", "cba"])
def test_each_column_comes_from_the_newest_served_item_that_states_it_in_any_order(
    pipeline_db: None, conn: Connection, tmp_path: Path, order: str  # noqa: F811
) -> None:
    # The database session's case (#2583 review): the newest item states no licence, so the
    # middle one's wins over the oldest one's, whichever arrives first.
    docs = {
        "a": _dated("item:a", "2026-11-01"),
        "c": _dated("item:c", "2026-06-01", licence={"status": "middle"}, category="Science"),
        "b": _dated("item:b", "2026-01-01", licence={"status": "oldest"}, category="History"),
    }
    for key in order:
        sync_episode(_metadata(tmp_path, f"item:{key}", docs[key]), None)
    source = _row(conn, "sources", _source_of(docs["a"]))
    assert json.loads(source["licence"]) == {"status": "middle"}
    assert source["category"] == "Science"
    assert source == {**source, **source_row_for(list(docs.values()))}


def test_an_item_that_stops_being_served_stops_deciding_its_source(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    old = _dated("item:old", "2026-01-01", title="Old name")
    new = _dated("item:new", "2026-11-01", title="New name")
    for doc in (old, new):
        sync_episode(_metadata(tmp_path, doc["episode"]["episode_id"], doc), None)
    assert _row(conn, "sources", _source_of(new))["title"] == "New name"
    conn.rollback()
    new["episode"]["unusable"] = True
    sync_episode(_metadata(tmp_path, "item:new", new), None)
    assert _row(conn, "sources", _source_of(new))["title"] == "Old name"
    assert _row(conn, "content_items", "item:new")["source_attrs"]["title"] == "New name"


def test_merge_source_rebuilds_the_source_from_the_served_items_and_reports_a_change(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    old = _dated("item:old", "2026-01-01", title="Old name", category="Science")
    new = _dated("item:new", "2026-11-01", title="New name")
    for doc in (old, new):
        sync_episode(_metadata(tmp_path, doc["episode"]["episode_id"], doc), None)
    conn.rollback()
    source = _row(conn, "sources", _source_of(new))
    conn.execute(text("UPDATE corpus.sources SET title = 'Drifted', category = NULL"))
    assert corpus_writer.merge_source(conn, source["source_id"]) is True
    merged = _row(conn, "sources", _source_of(new))
    assert (merged["title"], merged["category"]) == ("New name", "Science")
    assert corpus_writer.merge_source(conn, source["source_id"]) is False
    conn.execute(text("UPDATE corpus.content_items SET served = 0, unusable = true"))
    conn.execute(text("UPDATE corpus.sources SET title = 'Kept'"))
    assert corpus_writer.merge_source(conn, source["source_id"]) is False
    assert _row(conn, "sources", _source_of(new))["title"] == "Kept"
    conn.rollback()


def test_has_transcript_follows_the_items_transcript_documents(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta = _metadata(tmp_path, "item:t")
    assert sync_episode(meta, None) == "no_files"
    assert _row(conn, "content_items", "item:t")["has_transcript"] is False
    conn.rollback()
    assert sync_episode(meta, _write(tmp_path, BASE + ".txt", "Words.\n")) == "written"
    assert _row(conn, "content_items", "item:t")["has_transcript"] is True


def test_an_unreadable_publish_time_is_written_null_and_counted(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    corpus_writer.UNREADABLE.clear()
    doc = _doc("item:u", published_date="Tue, 3 Nov 2026 08:00 GMT")
    assert sync_episode(_metadata(tmp_path, "item:u", doc), None) == "no_files"
    assert _row(conn, "content_items", "item:u")["published_at"] is None
    assert corpus_writer.UNREADABLE == {"published_at": 1}


def test_an_item_whose_id_in_its_source_is_another_items_is_refused(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    missing = tmp_path / "none" / "x.txt"
    sync_episode(_metadata(tmp_path, "item:1"), missing)
    clash = _doc("item:2", guid="item:1")
    assert sync_episode(_metadata(tmp_path, "item:2", clash), missing) == "refused"
    found = conn.execute(text("SELECT count(*) FROM corpus.content_items")).scalar_one()
    assert found == 1


def test_an_item_moved_to_another_source_is_refused(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    missing = tmp_path / "none" / "x.txt"
    sync_episode(_metadata(tmp_path, "item:1"), missing)
    moved = _doc("item:1")
    moved["feed"]["feed_id"] = "sha256:" + "cd" * 32
    assert sync_episode(_metadata(tmp_path, "item:1", moved), missing) == "refused"
    assert conn.execute(text("SELECT count(*) FROM corpus.sources")).scalar_one() == 1


def test_a_held_lease_refuses_the_sync_and_writes_nothing(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    url: str,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcript = _write(tmp_path, BASE + ".txt", "Hello.\n")
    meta = _metadata(tmp_path, "item:l")
    other = create_engine(normalize_url(url))
    try:
        leases.acquire(other, [leases.LeaseRequest(leases.CORPUS, leases.EXCLUSIVE)], "migrate:t")
        assert sync_episode(meta, transcript) == "lease_refused"
        leases.release(other, "migrate:t")
        source = leases.source_resource(_source_of(_doc("item:l")))
        leases.acquire(other, [leases.LeaseRequest(source, leases.EXCLUSIVE)], "ingest:t")
        assert sync_episode(meta, transcript) == "lease_refused"
        monkeypatch.setenv(ENV_STRICT, "1")
        with pytest.raises(SyncFailed, match="lease_refused"):
            sync_episode(meta, transcript)
        leases.release(other, "ingest:t")
    finally:
        other.dispose()
    assert OUTCOMES["lease_refused"] == 3
    assert conn.execute(text("SELECT count(*) FROM corpus.content_items")).scalar_one() == 0
    assert conn.execute(text("SELECT count(*) FROM corpus.job_leases")).scalar_one() == 0


def test_a_lost_lease_rolls_the_sync_back(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def lost(*_args: object, **_kwargs: object) -> None:
        raise leases.LeaseLost("expired")

    monkeypatch.setattr(leases, "heartbeat", lost)
    transcript = _write(tmp_path, BASE + ".txt", "Hello.\n")
    assert sync_episode(_metadata(tmp_path, "item:x"), transcript) == "lease_lost"
    assert conn.execute(text("SELECT count(*) FROM corpus.sources")).scalar_one() == 0
    assert conn.execute(text("SELECT count(*) FROM corpus.job_leases")).scalar_one() == 0


def test_a_refused_item_is_counted_and_fails_only_when_strict(
    pipeline_db: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript = _write(tmp_path, BASE + ".txt", "x\n")
    _write(tmp_path, BASE + ".cleaned.adfree.txt", "x\n")
    meta = _metadata(tmp_path)
    assert sync_episode(meta, transcript) == "refused"
    monkeypatch.setenv(ENV_STRICT, "1")
    with pytest.raises(SyncFailed, match="refused"):
        sync_episode(meta, transcript)
    assert OUTCOMES["refused"] == 2


NEWS_BODY = "First paragraph.\n\nSecond paragraph.\n"


def _news_item(root: Path, body: str = NEWS_BODY, **fields: object) -> tuple[Path, Path]:
    """A news item as the text-in path writes it: metadata and body under a source run."""
    import hashlib

    run = root / "sources" / "news_article" / "example" / "run_20261124-060000"
    (run / "metadata").mkdir(parents=True, exist_ok=True)
    (run / "transcripts").mkdir(exist_ok=True)
    body_path = run / "transcripts" / "0001 - A headline.txt"
    body_path.write_text(body, encoding="utf-8")
    doc = {
        "content_type": "news_article",
        "item_id": "item:news_article:0001",
        "source_id": "source:0001",
        "url": "https://www.example.com/a/1",
        "title": "A headline",
        "published_at": "2026-11-22T01:00:09Z",
        "ingested_at": "2026-11-24T06:00:13Z",
        "fetched_at": "2026-11-24T06:00:10Z",
        "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "language": "en",
        "serveable": "summary",
        "news_article": {
            "editorial_type": "analysis",
            "text_status": "full",
            "extraction": "trafilatura",
            "extractor_version": "trafilatura/2.0.0",
        },
        **fields,
    }
    meta = run / "metadata" / "0001 - A headline.metadata.json"
    meta.write_text(json.dumps(doc), encoding="utf-8")
    return meta, body_path


@pytest.fixture
def news_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.publishers import Publisher, Registry

    publisher = Publisher(
        id="org:example-times",
        name="The Example Times",
        domains=("example.com",),
        sources=("source:0001",),
    )
    monkeypatch.setattr(corpus_writer, "_REGISTRY", Registry(publishers=(publisher,)))


def test_a_news_item_writes_its_source_item_and_article(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, body = _news_item(tmp_path)
    assert sync_episode(meta, body) == "written"
    item = _row(conn, "content_items", "item:news_article:0001")
    source = (
        conn.execute(select(sources).where(sources.c.source_id == item["source_id"]))
        .mappings()
        .one()
    )
    assert source["title"] == "The Example Times"
    assert item["source_attrs"]["title"] == "The Example Times"
    doc = (
        conn.execute(select(documents).where(documents.c.item_id == item["item_id"]))
        .mappings()
        .one()
    )
    assert (doc["kind"], doc["variant"], doc["version"], doc["change_kind"]) == (
        "article",
        "raw",
        1,
        "created",
    )
    assert doc["fetched_at"].isoformat() == "2026-11-24T06:00:10+00:00"
    assert (doc["extraction"], doc["extractor_version"]) == ("trafilatura", "trafilatura/2.0.0")
    assert _segment_texts(conn, item["item_id"], doc["document_id"]) == [
        "First paragraph.\n\n",
        "Second paragraph.\n",
    ]
    assert item["has_transcript"] is False


def test_an_unregistered_news_source_is_written_titled_from_its_url_and_never_renamed_by_a_link(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An item is never refused over its source's title. A source the registry does not name
    starts with its own URL's host and a WARNING to register it; its items name no title, so a
    merge keeps the stored one whatever site the newest item links to (source 98, 2026-12-10)."""
    from podcast_scraper.publishers import Registry

    monkeypatch.setattr(corpus_writer, "_REGISTRY", Registry(publishers=()))
    feed = "https://hn.algolia.com/api/v1/search_by_date?tags=front_page"
    meta, body = _news_item(tmp_path, url="https://zhoujingyu.com/a/1", source_url=feed)
    with caplog.at_level("WARNING"):
        assert sync_episode(meta, body) == "written"
    item = _row(conn, "content_items", "item:news_article:0001")
    title = select(sources.c.title).where(sources.c.source_id == item["source_id"])
    assert conn.execute(title).scalar_one() == "hn.algolia.com"
    assert item["source_attrs"]["title"] is None
    assert "Register this source" in caplog.text
    assert corpus_writer.merge_source(conn, item["source_id"]) is False
    assert conn.execute(title).scalar_one() == "hn.algolia.com"


def _bridge_of(db: Connection, natural_id: str) -> object:
    return db.execute(
        text(
            "SELECT s.body FROM corpus.item_sidecars s JOIN corpus.content_items i USING (item_id)"
            " WHERE i.natural_id = :n AND s.kind = 'bridge'"
        ),
        {"n": natural_id},
    ).scalar()


def test_a_news_items_bridge_is_synced_as_its_bridge_sidecar_and_a_changed_one_replaces_it(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, body = _news_item(tmp_path)
    bridge = meta.with_name("0001 - A headline.bridge.json")
    bridge.write_text('{"identities": []}', encoding="utf-8")
    assert sync_episode(meta, body) == "written"
    assert _bridge_of(conn, "item:news_article:0001") == {"identities": []}
    assert _row(conn, "content_items", "item:news_article:0001")["type_attrs"]["has_bridge"]
    conn.rollback()
    bridge.write_text('{"identities": [{"id": "org:x"}]}', encoding="utf-8")
    sync_episode(meta, body)
    assert _bridge_of(conn, "item:news_article:0001") == {"identities": [{"id": "org:x"}]}


def test_an_episode_with_no_transcript_still_syncs_its_bridge(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta = _metadata(tmp_path, "item:b1")
    meta.with_name("item_b1.bridge.json").write_text('{"identities": []}', encoding="utf-8")
    sync_episode(meta, None)
    assert _bridge_of(conn, "item:b1") == {"identities": []}


def test_a_changed_article_is_an_updated_version(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, body = _news_item(tmp_path)
    assert sync_episode(meta, body) == "written"
    meta, body = _news_item(tmp_path, body="First paragraph, corrected.\n")
    assert sync_episode(meta, body) == "superseded"
    item = _row(conn, "content_items", "item:news_article:0001")["item_id"]
    rows = conn.execute(
        select(documents.c.version, documents.c.change_kind)
        .where(documents.c.item_id == item)
        .order_by(documents.c.version)
    ).all()
    assert [tuple(r) for r in rows] == [(1, "created"), (2, "updated")]


def test_a_withdrawn_article_stays_withdrawn_when_its_files_are_synced_again(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The re-check withdraws on the rows only; the files still state the item served. A later sync
    of them (a retry, a rederive run) must neither serve it again nor write its body over the
    withdraw row (CRFC-006 B.1). Another news item still syncs."""
    from podcast_scraper.db import corpus_writer, news_recheck

    meta, body = _news_item(tmp_path)
    assert sync_episode(meta, body) == "written"
    item = _row(conn, "content_items", "item:news_article:0001")["item_id"]
    assert news_recheck.withdraw(conn, item) is True
    conn.commit()
    meta, body = _news_item(tmp_path, body="First paragraph, corrected.\n")
    assert sync_episode(meta, body) == "withdrawn"
    assert _row(conn, "content_items", "item:news_article:0001")["served"] == 0
    kinds = conn.execute(
        select(documents.c.version, documents.c.change_kind)
        .where(documents.c.item_id == item)
        .order_by(documents.c.version)
    ).all()
    assert [tuple(r) for r in kinds] == [(1, "created"), (2, news_recheck.WITHDRAW)]
    assert corpus_writer.WITHDRAW == news_recheck.WITHDRAW
    # No code path writes over a withdraw row: undoing a wrong withdrawal is a hand-written row
    # migration adding the next version over it (never a delete). Then the item is not
    # withdrawn, and its files sync again.
    withdraw_row = conn.execute(
        select(documents.c.document_id, documents.c.kind, documents.c.variant).where(
            documents.c.item_id == item, documents.c.change_kind == news_recheck.WITHDRAW
        )
    ).one()
    conn.execute(
        documents.insert().values(
            item_id=item,
            kind=withdraw_row.kind,
            variant=withdraw_row.variant,
            version=3,
            supersedes_id=withdraw_row.document_id,
            change_kind="corrected",
        )
    )
    conn.commit()
    assert corpus_writer.is_withdrawn(conn, "item:news_article:0001") is False


def test_an_article_that_does_not_hash_to_its_body_sha256_is_refused(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, body = _news_item(tmp_path, body_sha256="0" * 64)
    assert sync_episode(meta, body) == "refused"
    assert conn.execute(text("SELECT count(*) FROM corpus.content_items")).scalar_one() == 0


def _corpus_episode(root: Path, episode_id: str = "item:c", **episode: object) -> Path:
    run = root / "feeds" / "show" / "run_20261101-000000" / "metadata"
    run.mkdir(parents=True, exist_ok=True)
    return _metadata(run, episode_id, _doc(episode_id, **episode))


def test_an_episode_in_a_corpus_gets_its_flags(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    from podcast_scraper.db.corpus_flags import item_flags

    """``has_moments`` from the files; ``has_kg`` from the KG rows the sync wrote (none here);
    ``has_gi`` not from the GI file: it is the GI writer's, from the insights it writes (plan
    row 22, seam M2), so a GI file with no insight rows leaves it false."""
    meta = _corpus_episode(tmp_path)
    meta.with_name("item_c.gi.json").write_text("{}", encoding="utf-8")
    assert sync_episode(meta, None) == "no_files"
    item = _row(conn, "content_items", "item:c")
    rel = "feeds/show/run_20261101-000000/metadata/item_c.metadata.json"
    wanted = item_flags(tmp_path, rel)
    assert wanted is not None and wanted["has_gi"] is True
    assert (item["has_gi"], item["has_kg"]) == (False, False)
    assert item["has_moments"] == wanted["has_moments"]


def test_the_artifact_hooks_run_after_a_kept_sync_and_not_after_a_refused_one(
    pipeline_db: None,
    corpus_held: Callable[[], object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from podcast_scraper import stage_hooks

    calls: list[tuple[Path, Path | None, Path | None]] = []

    def record(m: Path, g: Path | None, k: Path | None) -> list[str]:
        calls.append((m, g, k))
        return []

    monkeypatch.setattr(stage_hooks, "artifact_rows", record)
    meta = _corpus_episode(tmp_path)
    gi = meta.with_name("item_c.gi.json")
    gi.write_text("{}", encoding="utf-8")
    assert sync_episode(meta, None) == "lease_refused"
    assert calls == []
    corpus_held()
    assert corpus_writer.flush_deferred(str(tmp_path)) == 0
    assert calls == [(meta, gi, None)]


def test_a_sync_leaves_the_gi_writers_flag_and_clears_an_unusable_episodes_moments(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An unusable episode's moments flag is cleared, as the importer leaves an item it writes no
    # flags for (review of #2597, point 3); has_gi stays the GI writer's (plan row 22, seam M2).
    from podcast_scraper.languages import UNUSABLE_FIELD

    monkeypatch.setattr(
        corpus_writer,
        "item_flags",
        lambda root, rel: (
            None
            if UNUSABLE_FIELD in json.loads((root / rel).read_text())["episode"]
            else {"has_gi": True, "has_kg": False, "has_moments": True}
        ),
    )
    meta = _corpus_episode(tmp_path)
    assert sync_episode(meta, None) == "no_files"
    assert _row(conn, "content_items", "item:c")["has_moments"] is True
    conn.execute(text("UPDATE corpus.content_items SET has_gi = true"))
    conn.commit()
    doc = json.loads(meta.read_text())
    doc["episode"][UNUSABLE_FIELD] = {"reason": "silence"}
    meta.write_text(json.dumps(doc), encoding="utf-8")
    assert sync_episode(meta, None) == "no_files"
    item = _row(conn, "content_items", "item:c")
    assert (item["has_gi"], item["has_kg"], item["has_moments"]) == (True, False, False)


def test_flags_that_cannot_be_read_refuse_the_item_and_are_not_retried(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The importer refuses such an item; failing it would retry it on every run (point 4).
    def corrupt(*_: object) -> None:
        raise ValueError("gi.json: Expecting value")

    monkeypatch.setattr(corpus_writer, "item_flags", corrupt)
    meta = _corpus_episode(tmp_path)
    assert sync_episode(meta, None) == "refused"
    assert str(meta) not in corpus_writer._DEFERRED
    assert conn.execute(text("SELECT count(*) FROM corpus.content_items")).scalar_one() == 0


def test_a_raising_artifact_hook_neither_stops_the_next_nor_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from podcast_scraper import stage_hooks

    seen: list[str] = []

    def broken(*_: object) -> str:
        raise RuntimeError("gi rows")

    def after(*_: object) -> str:
        seen.append("after")
        return "written"

    monkeypatch.setattr(
        stage_hooks, "_all", lambda: [SimpleNamespace(artifact_rows=[broken, after])]
    )
    meta = tmp_path / "x.metadata.json"
    assert stage_hooks.artifact_rows(meta, None, None) == ["failed", "written"]
    assert seen == ["after"]


def test_a_failed_artifact_hook_is_counted_and_raised_only_when_strict(
    pipeline_db: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper import stage_hooks

    monkeypatch.setattr(stage_hooks, "artifact_rows", lambda *_: ["failed", "written"])
    corpus_writer.OUTCOMES.clear()
    meta = _corpus_episode(tmp_path)
    assert sync_episode(meta, None) == "no_files"
    assert corpus_writer.OUTCOMES["hook_failed"] == 1
    assert corpus_writer._DEFERRED[str(meta)] == (None, corpus_writer.RETRANSCRIBED, ())
    monkeypatch.setattr(stage_hooks, "artifact_rows", lambda *_: ["written"])
    assert sync_episode(meta, None) == "no_files"
    assert str(meta) not in corpus_writer._DEFERRED
    monkeypatch.setattr(stage_hooks, "artifact_rows", lambda *_: ["failed", "written"])
    monkeypatch.setenv(corpus_writer.ENV_STRICT, "1")
    with pytest.raises(corpus_writer.SyncFailed, match="1 artifact_rows hooks failed"):
        sync_episode(meta, None)


def test_every_variant_is_written_with_its_own_cuts(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "Raw one.\nRaw two.\n")
    _write(tmp_path, BASE + ".cleaned.txt", "Clean one.\n")
    _write(tmp_path, BASE + ".adfree.txt", "Free one.\nFree two.\nFree three.\n")
    item = _item(conn, _source(conn))
    synced = sync_documents(conn, item, _files(tmp_path), change_kind=RETRANSCRIBED)
    assert sorted((d.variant, d.segments) for d in synced) == [
        ("adfree", 3),
        ("cleaned", 1),
        ("raw", 2),
    ]
    conn.rollback()


def test_a_translated_item_writes_its_source_raw_and_its_render_en(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, BASE + ".txt", "Hello.\n")
    _write(tmp_path, BASE + ".es.txt", "Hola.\n")
    _write(
        tmp_path,
        BASE + ".translation.json",
        json.dumps({"status": "translated", "units": [{"unit_id": "t0000.u01"}]}),
    )
    for name, words in ((".segments.json", "Hello."), (".es.segments.json", "Hola.")):
        cue = [{"start": 0.0, "end": 1.0, "text": words, "char_start": 0, "char_end": 6}]
        _write(tmp_path, BASE + name, json.dumps(cue))
    item = _item(conn, _source(conn))
    files = transcript_files(tmp_path, BASE, "es")
    synced = {d.variant: d for d in sync_documents(conn, item, files, change_kind=RETRANSCRIBED)}
    assert set(synced) == {"en", "raw"}
    assert joined_body(conn, item, synced["raw"].document_id) == "Hola.\n"
    assert joined_body(conn, item, synced["en"].document_id) == "Hello.\n"
    conn.rollback()


def test_no_transcript_body_is_its_own_outcome(pipeline_db: None, tmp_path: Path) -> None:
    meta = _metadata(tmp_path)
    assert sync_episode(meta, tmp_path / "gone" / f"{BASE}.txt") == "no_files"
    assert sync_episode(meta, tmp_path / f"{BASE}.vtt") == "no_files"
    assert OUTCOMES["no_files"] == 2


def test_a_podcasts_changed_transcript_is_counted_replaced_with_one_document_row(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta = _metadata(tmp_path, "item:s1")
    transcript = _write(tmp_path, BASE + ".txt", "First.\n")
    assert sync_episode(meta, transcript) == "written"
    _write(tmp_path, BASE + ".txt", "Second.\n")
    assert sync_episode(meta, transcript) == "replaced"
    item = _row(conn, "content_items", "item:s1")["item_id"]
    assert _versions(conn, item) == [(2, "retranscribed", False)]


def test_an_episode_whose_transcript_was_not_translated_syncs_its_body_raw(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """#2776: the stage writes a units-less, "skipped" ledger (only the title and description in
    English) beside an untranslated Spanish body. The nightly writer syncs the body as ``raw``; it
    was refused as an English render with no source while the ledger's existence meant a swap."""
    doc = _doc("item:es1", language="es", title="Senderos")
    doc["feed"]["language"] = "es"
    meta = _metadata(tmp_path, "item:es1", doc)
    transcript = _write(tmp_path, BASE + ".txt", "Hola.\n")
    _write(
        tmp_path,
        BASE + ".translation.json",
        json.dumps(
            {
                "status": "skipped",
                "skip_reason": "not_a_diarized_screenplay",
                "units": [],
                "title_en": "Trails",
            }
        ),
    )
    assert sync_episode(meta, transcript) == "written"
    item = _row(conn, "content_items", "item:es1")["item_id"]
    assert _versions(conn, item, "raw") == [(1, "created", False)]
    assert _versions(conn, item, "en") == []


def _spanish_episode(tmp_path: Path, natural_id: str) -> tuple[Path, Path]:
    doc = _doc(natural_id, language="es", title="Senderos")
    doc["feed"]["language"] = "es"
    return _metadata(tmp_path, natural_id, doc), _write(tmp_path, BASE + ".txt", "Hola.\n")


def _translated(tmp_path: Path) -> None:
    _write(
        tmp_path,
        BASE + ".translation.json",
        json.dumps({"status": "skipped", "units": [], "title_en": "Trails"}),
    )


def _title(conn: Connection, natural_id: str) -> tuple[str, Any]:  # noqa: F811
    row = _row(conn, "content_items", natural_id)
    return row["title"], (row["type_attrs"] or {}).get("title_original")


def test_the_first_nightly_order_writes_the_english_title_with_its_source(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Item 10 / #2776: the translation stage runs before the episode's rows sync
    (metadata_generation.py), so the row's first write is already English."""
    meta, transcript = _spanish_episode(tmp_path, "item:es2")
    _translated(tmp_path)
    assert sync_episode(meta, transcript) == "written"
    assert _title(conn, "item:es2") == ("Trails", "Senderos")


def test_a_translation_written_after_the_row_reaches_it_at_the_next_sync(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Item 10 / #2776: a row written before its translation (a retry, ``translate_only``) gets
    the English title and keeps the source beside it when the episode syncs again."""
    meta, transcript = _spanish_episode(tmp_path, "item:es3")
    assert sync_episode(meta, transcript) == "written"
    assert _title(conn, "item:es3") == ("Senderos", None)
    _translated(tmp_path)
    sync_episode(meta, transcript)
    assert _title(conn, "item:es3") == ("Trails", "Senderos")


def _english_row(
    tmp_path: Path, conn: Connection, natural_id: str  # noqa: F811
) -> tuple[Path, Path]:
    meta, transcript = _spanish_episode(tmp_path, natural_id)
    _translated(tmp_path)
    assert sync_episode(meta, transcript) == "written"
    assert _title(conn, natural_id) == ("Trails", "Senderos")
    return meta, transcript


def test_a_resync_with_no_transcript_keeps_the_english_title(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Batch 3 (2): a re-sync that reads no translation keeps the stored English title while the
    source's title is the one the row was translated from."""
    meta, _ = _english_row(tmp_path, conn, "item:es4")
    sync_episode(meta, None)
    assert _title(conn, "item:es4") == ("Trails", "Senderos")


@pytest.mark.parametrize("left", [None, "not json {", json.dumps({"title_en": ""})])
def test_a_resync_whose_translation_is_gone_unreadable_or_empty_keeps_the_english_title(
    pipeline_db: None, conn: Connection, tmp_path: Path, left: Optional[str]  # noqa: F811
) -> None:
    meta, transcript = _english_row(tmp_path, conn, "item:es5")
    sidecar = tmp_path / (BASE + ".translation.json")
    if left is None:
        sidecar.unlink()
    else:
        sidecar.write_text(left, encoding="utf-8")
    sync_episode(meta, transcript)
    assert _title(conn, "item:es5") == ("Trails", "Senderos")


def test_a_renamed_source_with_no_translation_takes_its_new_title(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The kept English is the translation of the old source title; a feed that renamed the
    episode serves the new title until the stage translates it."""
    meta, transcript = _english_row(tmp_path, conn, "item:es6")
    (tmp_path / (BASE + ".translation.json")).unlink()
    doc = _doc("item:es6", language="es", title="Caminos")
    doc["feed"]["language"] = "es"
    _metadata(tmp_path, "item:es6", doc)
    sync_episode(meta, transcript)
    assert _title(conn, "item:es6") == ("Caminos", None)


def _described_row(
    tmp_path: Path, conn: Connection, natural_id: str  # noqa: F811
) -> tuple[Path, Path]:  # noqa: F811
    doc = _doc(natural_id, language="es", title="Senderos", description="Charlas sobre senderos.")
    doc["feed"]["language"] = "es"
    meta = _metadata(tmp_path, natural_id, doc)
    transcript = _write(tmp_path, BASE + ".txt", "Hola.\n")
    _write(
        tmp_path,
        BASE + ".translation.json",
        json.dumps({"title_en": "Trails", "description_en": "Talks about trails."}),
    )
    assert sync_episode(meta, transcript) == "written"
    assert _description(conn, natural_id) == ("Talks about trails.", "Charlas sobre senderos.")
    return meta, transcript


def _description(conn: Connection, natural_id: str) -> tuple[Any, Any]:  # noqa: F811
    attrs = _row(conn, "content_items", natural_id)["type_attrs"] or {}
    return attrs.get("description"), attrs.get("description_original")


def test_a_resync_with_no_translation_keeps_the_english_description(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Batch 3 (2), every surface in English: the episode's description is kept as its title is."""
    meta, transcript = _described_row(tmp_path, conn, "item:es7")
    (tmp_path / (BASE + ".translation.json")).unlink()
    sync_episode(meta, transcript)
    assert _description(conn, "item:es7") == ("Talks about trails.", "Charlas sobre senderos.")
    assert _title(conn, "item:es7") == ("Trails", "Senderos")


def test_a_changed_description_with_no_translation_takes_the_new_text(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, transcript = _described_row(tmp_path, conn, "item:es8")
    (tmp_path / (BASE + ".translation.json")).unlink()
    doc = _doc("item:es8", language="es", title="Senderos", description="Charlas nuevas.")
    doc["feed"]["language"] = "es"
    _metadata(tmp_path, "item:es8", doc)
    sync_episode(meta, transcript)
    assert _description(conn, "item:es8") == ("Charlas nuevas.", None)


def _show_episode(tmp_path: Path, show_title: str) -> Path:
    from tests.unit.podcast_scraper.db.test_show_english import _CATEGORY, _DESCRIPTION

    run = tmp_path / "feeds" / "rss_es" / "run_20261211-000000" / "metadata"
    run.mkdir(parents=True, exist_ok=True)
    doc = _doc("item:es9", language="es", title="Senderos")
    doc["feed"].update(
        title=show_title, description=_DESCRIPTION, category=_CATEGORY, language="es"
    )
    (run / (BASE + ".txt")).write_text("Hola.\n", encoding="utf-8")
    return _metadata(run, "item:es9", doc)


def _show_row(conn: Connection) -> tuple[Any, Any, Any, Any, Any, Any]:  # noqa: F811
    row = _row(conn, "sources", source_natural_id(_doc("item:es9")))
    attrs = row["type_attrs"] or {}
    return (
        row["title"],
        attrs.get("title_original"),
        attrs.get("feed_description"),
        attrs.get("feed_description_original"),
        row["category"],
        attrs.get("category_original"),
    )


def _english_show(tmp_path: Path, conn: Connection) -> Path:  # noqa: F811
    from tests.unit.podcast_scraper.db.test_show_english import (
        _CATEGORY,
        _DESCRIPTION,
        _show,
        _TITLE,
    )

    meta = _show_episode(tmp_path, _TITLE)
    show_file = tmp_path / "feeds" / "rss_es" / "show.translation.json"
    show_file.write_text(json.dumps(_show()), encoding="utf-8")
    assert sync_episode(meta, meta.with_name(BASE + ".txt")) == "written"
    english = _show()["description_en"]
    assert _show_row(conn) == ("Trail Sessions", _TITLE, english, _DESCRIPTION, "Sports", _CATEGORY)
    show_file.unlink()
    return meta


def test_a_resync_with_no_show_file_keeps_the_shows_english(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The show's name, description and category, kept as an episode's title is."""
    meta = _english_show(tmp_path, conn)
    before = _show_row(conn)
    sync_episode(meta, meta.with_name(BASE + ".txt"))
    assert _show_row(conn) == before


def test_a_renamed_show_with_no_show_file_takes_its_new_name(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    from tests.unit.podcast_scraper.db.test_show_english import _CATEGORY

    _english_show(tmp_path, conn)
    meta = _show_episode(tmp_path, "Charlas de Sendero")
    sync_episode(meta, meta.with_name(BASE + ".txt"))
    title, original, _, _, category, category_original = _show_row(conn)
    assert (title, original) == ("Charlas de Sendero", None)
    assert (category, category_original) == ("Sports", _CATEGORY)


def test_every_content_type_the_writers_write_states_its_version_policy() -> None:
    from podcast_scraper.db.corpus_keys import NEWS_ARTICLE

    assert DOCUMENT_VERSIONS == {"podcast_episode": False, NEWS_ARTICLE: True}


def test_anything_else_is_counted_failed(
    pipeline_db: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse() -> None:
        raise RuntimeError("database gone")

    monkeypatch.setattr(engines, "pipeline_rw_engine", refuse)
    transcript = _write(tmp_path, BASE + ".txt", "x\n")
    assert sync_episode(_metadata(tmp_path), transcript) == "failed"
    assert OUTCOMES["failed"] == 1


def test_a_failed_write_is_kept_and_a_later_retry_syncs_it(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = engines.pipeline_rw_engine

    def gone() -> None:
        raise RuntimeError("database gone")

    monkeypatch.setattr(engines, "pipeline_rw_engine", gone)
    meta = _metadata(tmp_path, "item:f")
    assert sync_episode(meta, None) == "failed"
    assert corpus_writer.flush_deferred(str(tmp_path)) == 1
    assert (tmp_path / corpus_writer.DEFERRED_FILE).exists()
    monkeypatch.setattr(engines, "pipeline_rw_engine", real)
    assert corpus_writer.retry_deferred(str(tmp_path)) == 0
    assert not (tmp_path / corpus_writer.DEFERRED_FILE).exists()
    assert _row(conn, "content_items", "item:f")["served"] == 1


def test_a_refused_item_is_not_kept_for_a_retry(pipeline_db: None, tmp_path: Path) -> None:
    transcript = _write(tmp_path, BASE + ".txt", "x\n")
    _write(tmp_path, BASE + ".cleaned.adfree.txt", "x\n")
    assert sync_episode(_metadata(tmp_path), transcript) == "refused"
    assert corpus_writer._DEFERRED == {}


def test_a_run_that_raises_keeps_its_deferred_episodes_without_retrying(
    pipeline_db: None,
    corpus_held: Callable[[], object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meta = _metadata(tmp_path, "item:z")
    assert sync_episode(meta, None) == "lease_refused"
    corpus_held()
    tried: list[str] = []
    monkeypatch.setattr(corpus_writer, "sync_episode", lambda path, *a, **k: tried.append(path))
    assert corpus_writer.flush_deferred(str(tmp_path), retry=False) == 1
    assert tried == []
    kept = (tmp_path / corpus_writer.DEFERRED_FILE).read_text().splitlines()
    assert [json.loads(line)["metadata"] for line in kept] == [str(meta)]


def test_the_metadata_hook_joins_a_relative_path_keeps_an_absolute_one_and_syncs_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from podcast_scraper.workflow import metadata_generation

    calls: list[tuple[Path, Path | None]] = []
    monkeypatch.setattr(
        corpus_writer,
        "sync_episode",
        lambda meta, transcript, change_kind, written: calls.append((meta, transcript)),
    )
    hook = metadata_generation._sync_corpus_rows
    hook("/out/metadata/e.metadata.json", "/out", "transcripts/e.txt")
    hook("/out/metadata/e.metadata.json", "/elsewhere", "/app/output/transcripts/e.txt")
    hook("/out/metadata/e.metadata.json", "/out", None)
    assert calls == [
        (Path("/out/metadata/e.metadata.json"), Path("/out/transcripts/e.txt")),
        (Path("/out/metadata/e.metadata.json"), Path("/app/output/transcripts/e.txt")),
        (Path("/out/metadata/e.metadata.json"), None),
    ]


@pytest.mark.parametrize(
    "stage, kind",
    [
        ("full", RETRANSCRIBED),
        (None, RETRANSCRIBED),
        ("retranscript_only", RETRANSCRIBED),
        ("translate_only", "translated"),
        ("repunctuate_only", "repunctuated"),
        ("relabel_only", "corrected"),
        ("rediarize_only", "corrected"),
        ("rederive_only", "corrected"),
    ],
)
def test_the_metadata_hook_records_the_change_its_runs_stage_makes(
    stage: str | None, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.workflow import metadata_generation

    kinds: list[str] = []
    monkeypatch.setattr(
        corpus_writer,
        "sync_episode",
        lambda meta, transcript, change_kind, written: kinds.append(change_kind),
    )
    metadata_generation._sync_corpus_rows("/out/metadata/e.metadata.json", "/out", None, stage)
    assert kinds == [kind]


def test_a_translate_only_rerun_records_its_new_version_as_translated(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    from podcast_scraper.workflow import metadata_generation

    meta = _metadata(tmp_path, "item:t")
    _write(tmp_path, BASE + ".txt", "First.\n")
    assert metadata_generation._sync_corpus_rows(str(meta), str(tmp_path), BASE + ".txt") == (
        "written"
    )
    _write(tmp_path, BASE + ".txt", "Second.\n")
    assert (
        metadata_generation._sync_corpus_rows(
            str(meta), str(tmp_path), BASE + ".txt", "translate_only"
        )
        == "replaced"
    )
    item = _row(conn, "content_items", "item:t")["item_id"]
    assert _versions(conn, item) == [(2, "translated", False)]


def test_an_episode_with_no_transcript_still_gets_its_rows(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    assert sync_episode(_metadata(tmp_path, "item:n"), None) == "no_files"
    assert _row(conn, "content_items", "item:n")["served"] == 1


def test_after_an_import_a_synced_item_keeps_the_columns_its_imported_items_state(
    pipeline_db: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    from podcast_scraper.db.importers.corpus_items import import_corpus
    from podcast_scraper.publishers import Registry

    run = tmp_path / "feeds" / "show" / "run_20261101-000000" / "metadata"
    run.mkdir(parents=True)
    old = _doc("item:old", published_date="2026-01-01T00:00:00+00:00")
    old["feed"]["category"] = "Science"
    _metadata(run, "item:old", old)
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        assert (
            import_corpus(db, tmp_path, registry=Registry(publishers=()), unlisted="review").refused
            == []
        )
    engine.dispose()
    new = _doc("item:new", published_date="2026-11-01T00:00:00+00:00")
    assert sync_episode(_metadata(run, "item:new", new), None) == "no_files"
    assert _row(conn, "sources", _source_of(new))["category"] == "Science"


@pytest.mark.parametrize(
    "path, rel",
    [
        ("/srv/c/feeds/f/run_1/metadata/e.metadata.json", "feeds/f/run_1/metadata/e.metadata.json"),
        (
            "/srv/c/sources/news/s/run_1/metadata/e.metadata.json",
            "sources/news/s/run_1/metadata/e.metadata.json",
        ),
        ("/srv/c/run_1/metadata/e.metadata.json", "run_1/metadata/e.metadata.json"),
        ("/srv/c/metadata/e.metadata.json", "metadata/e.metadata.json"),
        ("/srv/c/elsewhere/e.metadata.json", None),
    ],
)
def test_the_corpus_relpath_is_the_longest_end_in_a_corpus_layout(path: str, rel: object) -> None:
    assert corpus_writer.corpus_relpath(Path(path)) == rel


def test_a_sync_stores_its_corpus_path_and_bridge(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    run = tmp_path / "feeds" / "show" / "run_1" / "metadata"
    run.mkdir(parents=True)
    meta = _metadata(run, "item:p")
    meta.with_name("item_p.bridge.json").write_text("{}", encoding="utf-8")
    assert sync_episode(meta, None) == "no_files"
    attrs = _row(conn, "content_items", "item:p")["type_attrs"]
    assert attrs["metadata_relative_path"] == "feeds/show/run_1/metadata/item_p.metadata.json"
    assert attrs["has_bridge"] is True
    assert corpus_writer.UNPLACED["metadata_relative_path"] == 0


def test_a_metadata_file_in_no_corpus_layout_is_counted(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    assert sync_episode(_metadata(tmp_path, "item:u"), None) == "no_files"
    assert "metadata_relative_path" not in _row(conn, "content_items", "item:u")["type_attrs"]
    assert corpus_writer.UNPLACED["metadata_relative_path"] == 1


def test_the_sources_type_attrs_follow_its_newest_item(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    old = _doc("item:o", published_date="2026-01-01T00:00:00+00:00")
    old["feed"]["description"] = "Old blurb."
    old["feed"]["url"] = "https://example/feed.xml"
    new = _doc("item:n", published_date="2026-11-01T00:00:00+00:00")
    new["feed"]["description"] = "New blurb."
    for doc in (new, old):
        assert sync_episode(_metadata(tmp_path, doc["episode"]["episode_id"], doc), None) == (
            "no_files"
        )
    attrs = _row(conn, "sources", _source_of(new))["type_attrs"]
    assert attrs == {"feed_description": "New blurb.", "feed_rss_url": "https://example/feed.xml"}


def test_a_reimport_after_a_sync_is_accepted(
    pipeline_db: None, url: str, tmp_path: Path  # noqa: F811
) -> None:
    from podcast_scraper.db.importers.corpus_items import import_corpus
    from podcast_scraper.publishers import Registry

    run = tmp_path / "feeds" / "show" / "run_20261101-000000" / "metadata"
    run.mkdir(parents=True)
    meta = _metadata(run, "item:b")
    meta.with_name("item_b.bridge.json").write_text("{}", encoding="utf-8")
    assert sync_episode(meta, None) == "no_files"
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        assert (
            import_corpus(db, tmp_path, registry=Registry(publishers=()), unlisted="review").refused
            == []
        )
    engine.dispose()


def _segment_texts(db: Connection, item_id: int, document_id: int) -> list[str]:
    return [
        r[0]
        for r in db.execute(
            select(segments.c.text)
            .where(and_(segments.c.item_id == item_id, segments.c.document_id == document_id))
            .order_by(segments.c.seq)
        )
    ]


def test_a_reprocessed_item_moves_the_newest_processing_time(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The enrichment staleness clock under rows (intents.newest_item_ingested_at) is the newest
    item's processing time, so it must move when an item is reprocessed, not only when it is
    first written (database, 2026-11-30)."""
    from datetime import datetime, timezone

    from podcast_scraper.db.intents import newest_item_ingested_at

    assert newest_item_ingested_at(conn) is None
    doc = _doc("item:r")
    doc["processing"] = {"processing_timestamp": "2026-11-21T02:00:00Z"}
    sync_episode(_metadata(tmp_path, "item:r", doc), None)
    assert newest_item_ingested_at(conn) == datetime(2026, 11, 21, 2, tzinfo=timezone.utc)
    conn.rollback()
    doc["processing"] = {"processing_timestamp": "2026-11-29T04:00:00Z"}
    sync_episode(_metadata(tmp_path, "item:r", doc), None)
    assert newest_item_ingested_at(conn) == datetime(2026, 11, 29, 4, tzinfo=timezone.utc)


ART = ".podcast_scraper/corpus-art/sha256/aa/bb/" + "a" * 64 + ".jpg"
FEED_ART = ".podcast_scraper/corpus-art/sha256/cc/dd/" + "c" * 64 + ".png"


def _art_episode(tmp_path: Path) -> tuple[Path, dict]:
    run = tmp_path / "corpus" / "feeds" / "rss_art" / "run_1" / "metadata"
    run.mkdir(parents=True)
    doc = _doc("item:art", image_local_relpath=ART)
    doc["feed"]["image_local_relpath"] = FEED_ART
    meta = run / "item_art.metadata.json"
    meta.write_text(json.dumps(doc), encoding="utf-8")
    return meta, doc


def _stored(store: Path, ref: str, body: bytes) -> None:
    path = store / ref.split("corpus-art/", 1)[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


@pytest.mark.parametrize("placed", [False, True], ids=["corpus-store", "assets-root"])
def test_a_sync_registers_the_art_the_run_stored(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    placed: bool,
) -> None:
    """Art the metadata stage stored is the item's and its source's registered asset once the
    item is synced, so it shows without re-running import-assets (plan row 14): in the corpus's
    store, or the assets root's once the setting is set."""
    from podcast_scraper.db import intents

    meta, doc = _art_episode(tmp_path)
    if placed:
        monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(tmp_path / "assets"))
        store = tmp_path / "assets" / "corpus-art"
    else:
        monkeypatch.delenv("PODCAST_ASSETS_ROOT", raising=False)
        store = tmp_path / "corpus" / ".podcast_scraper" / "corpus-art"
    _stored(store, ART, b"episode")
    _stored(store, FEED_ART, b"feed")
    assert sync_episode(meta, None) == "no_files"
    item = _row(conn, "content_items", "item:art")
    source = _row(conn, "sources", _source_of(doc))
    episode = intents.owner_assets(conn, "item", "artwork", [item["item_id"]])
    feed = intents.owner_assets(conn, "source", "artwork", [source["source_id"]])
    assert episode[item["item_id"]]["path"] == "corpus-art/" + ART.split("corpus-art/", 1)[1]
    assert feed[source["source_id"]]["path"] == "corpus-art/" + FEED_ART.split("corpus-art/", 1)[1]
    assert item["artwork_asset_id"] is not None and source["artwork_asset_id"] is not None


def test_art_the_run_did_not_store_is_not_registered(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, doc = _art_episode(tmp_path)
    assert sync_episode(meta, None) == "no_files"
    assert _row(conn, "content_items", "item:art")["artwork_asset_id"] is None
    assert _row(conn, "sources", _source_of(doc))["artwork_asset_id"] is None
    assert conn.execute(text("SELECT count(*) FROM corpus.assets")).scalar_one() == 0


def _news_kg(meta: Path, source_props: dict) -> None:
    """The item's KG file as ``kg/v3.py`` writes a news item's: its Source node's properties."""
    kg = {
        "schema_version": "3.0",
        "item_id": "item:news_article:0001",
        "content_type": "news_article",
        "nodes": [
            {"id": "source:0001", "type": "Source", "properties": source_props},
            {
                "id": "item:news_article:0001",
                "type": "ContentItem",
                "properties": {"title": "A headline"},
            },
        ],
        "edges": [],
    }
    meta.with_name("0001 - A headline.kg.json").write_text(json.dumps(kg), encoding="utf-8")


def _source_type_attrs(db: Connection) -> object:
    return db.execute(
        text("SELECT type_attrs FROM corpus.sources WHERE natural_id = 'source:0001'")
    ).scalar_one()


_FEED = {
    "title": "  Example feed ",
    "source_kind": "news",
    "transport": "rss",
    "url": "https://www.example.com/feed.xml",
}


@pytest.mark.parametrize(
    "props, want",
    [
        pytest.param(
            _FEED,
            {
                "feed_title": "  Example feed ",
                "feed_url": "https://www.example.com/feed.xml",
                "transport": "rss",
            },
            id="all",
        ),
        pytest.param(
            {"title": "Example feed", "source_kind": "news"},
            {"feed_title": "Example feed"},
            id="title_only",
        ),
    ],
)
def test_a_news_items_kg_stores_its_feeds_own_attributes_on_its_source(
    pipeline_db: None,  # noqa: F811
    news_registry: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    props: dict,
    want: dict,
) -> None:
    """Plan row 24, item 11 (database, 2026-12-02): the news feed's own title, transport and URL,
    which only the KG file's Source node states, are ``sources.type_attrs`` keys as written;
    ``sources.title`` keeps the publisher's name. A merge of the source from its items (the next
    item's sync, a recheck) keeps them."""
    meta, body = _news_item(tmp_path)
    _news_kg(meta, props)
    assert sync_episode(meta, body) == "written"
    assert sync_episode(meta, body) in ("written", "unchanged")
    assert _source_type_attrs(conn) == want
    source_id = conn.execute(
        text("SELECT source_id FROM corpus.sources WHERE natural_id = 'source:0001'")
    ).scalar_one()
    corpus_writer.merge_source(conn, source_id)
    assert _source_type_attrs(conn) == want
    assert _row(conn, "sources", "source:0001")["title"] == "The Example Times"


def _news_kg_with_publisher(meta: Path) -> None:
    """The KG file ``kg/v3_file.py`` writes when the registry names the item's source: its
    publisher's Organization node and the PUBLISHED_BY edge."""
    _news_kg(meta, {"title": "Example feed", "source_kind": "news"})
    path = meta.with_name("0001 - A headline.kg.json")
    kg = json.loads(path.read_text(encoding="utf-8"))
    kg["nodes"].append(
        {
            "id": "org:example-times",
            "type": "Organization",
            "properties": {"name": "The Example Times", "label": "The Example Times"},
        }
    )
    kg["edges"].append({"type": "PUBLISHED_BY", "from": "source:0001", "to": "org:example-times"})
    path.write_text(json.dumps(kg), encoding="utf-8")


def _publisher_of(db: Connection, natural_id: str = "source:0001") -> object:
    return db.execute(
        text("SELECT publisher_id FROM corpus.sources WHERE natural_id = :n"), {"n": natural_id}
    ).scalar_one()


def _entity_id(db: Connection, natural_id: str) -> object:
    return db.execute(
        text("SELECT entity_id FROM corpus.entities WHERE natural_id = :n"), {"n": natural_id}
    ).scalar_one_or_none()


def test_the_first_item_of_a_registered_source_sets_its_publisher(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``sources.publisher_id`` (the rows graph's PUBLISHED_BY) is the registry's publisher's
    entity, set by the item's own sync: the org's entity row is written by the KG import, so the
    source is merged after it (batch 3, database 2026-12-11)."""
    meta, body = _news_item(tmp_path)
    _news_kg_with_publisher(meta)
    assert sync_episode(meta, body) == "written"
    org = _entity_id(conn, "org:example-times")
    assert org is not None and _publisher_of(conn) == org


def test_no_entity_row_for_the_publisher_leaves_it_null_and_creates_none(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, body = _news_item(tmp_path)
    _news_kg(meta, {"title": "Example feed", "source_kind": "news"})
    assert sync_episode(meta, body) == "written"
    assert _publisher_of(conn) is None
    assert _entity_id(conn, "org:example-times") is None


def test_a_source_the_registry_drops_loses_its_publisher(
    pipeline_db: None,  # noqa: F811
    news_registry: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from podcast_scraper.publishers import Registry

    meta, body = _news_item(tmp_path)
    _news_kg_with_publisher(meta)
    assert sync_episode(meta, body) == "written"
    assert _publisher_of(conn) is not None
    source_id = _row(conn, "sources", "source:0001")["source_id"]
    monkeypatch.setattr(corpus_writer, "_REGISTRY", Registry(()))
    corpus_writer.merge_source(conn, source_id, registry=corpus_writer._registry())
    assert _publisher_of(conn) is None


def test_merge_source_without_a_registry_keeps_the_publisher(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, body = _news_item(tmp_path)
    _news_kg_with_publisher(meta)
    assert sync_episode(meta, body) == "written"
    org = _publisher_of(conn)
    source_id = _row(conn, "sources", "source:0001")["source_id"]
    corpus_writer.merge_source(conn, source_id)
    assert _publisher_of(conn) == org


def test_a_source_with_no_served_item_still_gets_its_publisher(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, body = _news_item(tmp_path)
    _news_kg_with_publisher(meta)
    assert sync_episode(meta, body) == "written"
    conn.execute(text("UPDATE corpus.sources SET publisher_id = NULL"))
    conn.execute(text("UPDATE corpus.content_items SET served = 0, unusable = true"))
    source_id = _row(conn, "sources", "source:0001")["source_id"]
    assert corpus_writer.merge_source(conn, source_id, registry=corpus_writer._registry())
    assert _publisher_of(conn) == _entity_id(conn, "org:example-times")


def test_a_podcast_the_registry_does_not_name_has_no_publisher(
    pipeline_db: None, news_registry: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta, doc = _art_episode(tmp_path)
    sync_episode(meta, None)
    assert _publisher_of(conn, _source_of(doc)) is None


def test_a_news_kg_whose_source_node_holds_an_unknown_key_is_refused(
    pipeline_db: None,  # noqa: F811
    news_registry: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
) -> None:
    meta, body = _news_item(tmp_path)
    _news_kg(meta, {**_FEED, "colour": "blue"})
    assert sync_episode(meta, body) == "refused"
    assert (
        conn.execute(
            text("SELECT count(*) FROM corpus.sources WHERE natural_id = 'source:0001'")
        ).scalar_one()
        == 0
    )


def test_import_kg_merges_the_feeds_own_attributes_into_its_sources_type_attrs(
    conn: Connection,  # noqa: F811
) -> None:
    from podcast_scraper.db.importers.corpus_kg import import_kg

    source = _source(conn, "source:0001", content_type="news_article", type_attrs={"kept": 1})
    item = _item(conn, source, "news_article:0001", content_type="news_article")
    kg = {
        "nodes": [
            {"id": "source:0001", "type": "Source", "properties": {"title": "Feed", "url": "u"}},
            {"id": "item:news_article:0001", "type": "ContentItem", "properties": {}},
        ],
        "edges": [],
    }
    import_kg(conn, item, kg, published_at=None, content_type="news_article")
    assert _source_type_attrs(conn) == {"kept": 1, "feed_title": "Feed", "feed_url": "u"}
    conn.rollback()


def _kg_rows_of(db: Connection, natural_ids: list) -> dict:
    """Each item's KG rows by natural ids, and every source's title and ``type_attrs``."""
    out: dict = {}
    for nid in natural_ids:
        on = {"n": nid}
        out[nid] = {
            "item_nodes": [
                tuple(r)
                for r in db.execute(
                    text(
                        "SELECT e.natural_id, n.position, n.props FROM corpus.item_nodes n"
                        " JOIN corpus.entities e USING (entity_id)"
                        " JOIN corpus.content_items i USING (item_id)"
                        " WHERE i.natural_id = :n ORDER BY n.position"
                    ),
                    on,
                ).all()
            ],
            "item_entities": [
                tuple(r)
                for r in db.execute(
                    text(
                        "SELECT e.natural_id, ie.role, ie.edge_props FROM corpus.item_entities ie"
                        " JOIN corpus.entities e USING (entity_id)"
                        " JOIN corpus.content_items i USING (item_id)"
                        " WHERE i.natural_id = :n ORDER BY 1, 2"
                    ),
                    on,
                ).all()
            ],
            "person_roles": [
                tuple(r)
                for r in db.execute(
                    text(
                        "SELECT e.natural_id, r.role FROM corpus.person_roles r"
                        " JOIN corpus.entities e ON e.entity_id = r.person_id"
                        " JOIN corpus.content_items i USING (item_id)"
                        " WHERE i.natural_id = :n ORDER BY 1, 2"
                    ),
                    on,
                ).all()
            ],
            "flags": tuple(
                db.execute(
                    text(
                        "SELECT has_kg, has_gi, has_moments FROM corpus.content_items"
                        " WHERE natural_id = :n"
                    ),
                    on,
                ).one()
            ),
        }
    out["sources"] = [
        tuple(r)
        for r in db.execute(
            text("SELECT natural_id, title, type_attrs FROM corpus.sources ORDER BY natural_id")
        ).all()
    ]
    return out


def test_the_nightly_writes_a_news_items_kg_rows_as_the_importer_does(
    pipeline_db: None, url: str, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Plan row 24, item 11 (database, 2026-12-02): the nightly sync wrote no KG rows for a news
    item (row 22 added them for episodes only), so a news item synced after the cut-over had no
    entities, bylines or feed attributes. Each news item of the app-validation corpus synced by
    the nightly has the importer's item_nodes, item_entities, person_roles and source row, and its
    Source and ContentItem nodes rebuilt from those rows are its file's."""
    import shutil

    from podcast_scraper.db.importers.corpus_items import import_corpus
    from tests._news_kg import APP_VALIDATION_CORPUS, news_kg_files, news_nodes_differ

    news = Path("sources") / "news_article"
    shutil.copytree(APP_VALIDATION_CORPUS / news, tmp_path / news)
    files = news_kg_files(tmp_path)
    assert len(files) == 7
    for meta in sorted((tmp_path / news).glob("*/*/metadata/*.metadata.json")):
        body = meta.parents[1] / "transcripts" / (meta.name[: -len(".metadata.json")] + ".txt")
        assert sync_episode(meta, body) == "written", meta.name
    nightly = _kg_rows_of(conn, sorted(files))
    nodes_differ = news_nodes_differ(conn, files)
    conn.rollback()
    _empty_corpus(url)
    with conn.begin():
        import_corpus(conn, tmp_path, derived=False, unlisted="review")
        imported = _kg_rows_of(conn, sorted(files))
        conn.rollback()
    assert any(rows["item_nodes"] for rows in imported.values() if isinstance(rows, dict))
    assert nightly == imported
    assert nodes_differ == {}


# -- Under rows, an existing item's rows are not replaced from a file its run did not write ------
#
# Lock rehearsal C1 (2026-12-06): 0066 rewrote the bridge, KG and GI rows of the items it re-keyed
# and left their files as they were. A re-sync of such an item from those files (a relabel_only
# reprocess with GI and KG off, a deferred retry) would put the old ids back.

#: The lock rehearsal's exception item 02e24b58 after 0066: its bridge row names the exception id
#: its own identity; its file on disk still holds the join 0066 undid in the rows.
_BRIDGE_FILE = {
    "identities": [{"id": "topic:control-legacy", "aliases": ["topic:legacy-of-control"]}],
    "fuzzy_merges": [{"gi_id": "topic:control-legacy", "kg_id": "topic:legacy-of-control"}],
}
_BRIDGE_ROW = {"identities": [{"id": "topic:legacy-of-control", "aliases": []}], "fuzzy_merges": []}


def _bridge_path(meta: Path) -> Path:
    return meta.with_name(meta.name.replace(".metadata.json", ".bridge.json"))


def _migrated_bridge(db: Connection, tmp_path: Path, episode_id: str = "item:b2") -> Path:
    """An episode synced from its files, then its bridge row rewritten as a rows migration does."""
    meta = _metadata(tmp_path, episode_id)
    _bridge_path(meta).write_text(json.dumps(_BRIDGE_FILE), encoding="utf-8")
    sync_episode(meta, None)
    db.execute(
        text(
            "UPDATE corpus.item_sidecars SET body = CAST(:b AS jsonb) WHERE kind = 'bridge' AND "
            "item_id = (SELECT item_id FROM corpus.content_items WHERE natural_id = :n)"
        ),
        {"b": json.dumps(_BRIDGE_ROW), "n": episode_id},
    )
    db.commit()
    return meta


@pytest.fixture
def rows_served(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")


def test_under_rows_a_resync_that_wrote_no_bridge_keeps_the_stored_bridge_row_and_says_so(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    meta = _migrated_bridge(conn, tmp_path)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with caplog.at_level("INFO", logger=corpus_writer.logger.name):
        sync_episode(meta, None)
    assert _bridge_of(conn, "item:b2") == _BRIDGE_ROW
    kept = [r.getMessage() for r in caplog.records if "rows kept" in r.getMessage()]
    assert kept == ["corpus write: item:b2: rows kept, no file of this run's for bridge"]


def test_under_rows_a_resync_that_wrote_the_bridge_replaces_the_stored_row(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    meta = _migrated_bridge(conn, tmp_path)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    sync_episode(meta, None, written=[_bridge_path(meta)])
    assert _bridge_of(conn, "item:b2") == _BRIDGE_FILE


def test_under_rows_a_new_items_bridge_is_written_whatever_its_run_wrote(
    pipeline_db: None, rows_served: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta = _metadata(tmp_path, "item:b3")
    _bridge_path(meta).write_text(json.dumps(_BRIDGE_FILE), encoding="utf-8")
    sync_episode(meta, None)
    assert _bridge_of(conn, "item:b3") == _BRIDGE_FILE


def test_outside_rows_a_resync_still_replaces_the_stored_bridge_row_from_its_file(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta = _migrated_bridge(conn, tmp_path)
    sync_episode(meta, None)
    assert _bridge_of(conn, "item:b2") == _BRIDGE_FILE


def _kg_with_topic(meta: Path, topic: str) -> Path:
    kg = {
        "schema_version": "3.0",
        "item_id": "item:k2",
        "content_type": "podcast_episode",
        "nodes": [
            {"id": "episode:k2", "type": "ContentItem", "properties": {"title": "E"}},
            {
                "id": f"topic:{topic}",
                "type": "Topic",
                "properties": {"label": topic, "slug": topic},
            },
        ],
        "edges": [{"type": "MENTIONS", "from": f"topic:{topic}", "to": "episode:k2"}],
    }
    path = meta.with_name(meta.name.replace(".metadata.json", ".kg.json"))
    path.write_text(json.dumps(kg), encoding="utf-8")
    return path


def _node_ids(db: Connection, natural_id: str) -> list:
    return list(
        db.execute(
            text(
                "SELECT e.natural_id FROM corpus.item_nodes n JOIN corpus.entities e USING "
                "(entity_id) JOIN corpus.content_items i USING (item_id) WHERE i.natural_id = :n "
                "AND e.type = 'topic'"
            ),
            {"n": natural_id},
        ).scalars()
    )


def test_under_rows_an_existing_items_kg_rows_are_replaced_only_by_a_kg_file_its_run_wrote(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    """The stored rows stand for a migrated item's (0066 re-keyed them); the file beside it, which
    differs from them, is not the run's own until the run reports it written."""
    meta = _metadata(tmp_path, "item:k2")
    _kg_with_topic(meta, "alpha")
    sync_episode(meta, None)
    assert _node_ids(conn, "item:k2") == ["topic:alpha"]
    conn.rollback()
    kg = _kg_with_topic(meta, "beta")
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    sync_episode(meta, None)
    assert _node_ids(conn, "item:k2") == ["topic:alpha"]
    conn.rollback()
    sync_episode(meta, None, written=[kg])
    assert _node_ids(conn, "item:k2") == ["topic:beta"]


def test_under_rows_an_existing_items_gi_file_goes_to_the_hooks_only_when_its_run_wrote_it(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    from podcast_scraper import stage_hooks

    meta = _metadata(tmp_path, "item:g2")
    sync_episode(meta, _write(tmp_path, BASE + ".txt", "Hello.\n"))
    gi = meta.with_name(meta.name.replace(".metadata.json", ".gi.json"))
    gi.write_text("{}", encoding="utf-8")
    conn.execute(
        text(
            "INSERT INTO corpus.insights (natural_id, item_id, document_id, insight_type, rank, "
            "routing_tag, text_origin, text) SELECT 'insight:1', d.item_id, d.document_id, "
            "'claim', 1, 'surface', 'authored', 'x' FROM corpus.documents d "
            "JOIN corpus.content_items i "
            "USING (item_id) WHERE i.natural_id = 'item:g2' LIMIT 1"
        )
    )
    conn.commit()
    seen: list = []

    def hooks(meta: Path, gi_path: Path | None, kg_path: Path | None) -> list[str]:
        seen.append(gi_path)
        return ["unchanged"]

    monkeypatch.setattr(stage_hooks, "artifact_rows", hooks)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    sync_episode(meta, None)
    sync_episode(meta, None, written=[gi])
    assert seen == [None, gi]


def test_under_rows_a_stored_key_the_metadata_does_not_state_survives_and_a_stated_one_changes(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    """0063 wrote ``podcast_ns`` into the rows of episodes whose metadata files have none."""
    meta = _metadata(tmp_path, "item:p2")
    sync_episode(meta, None)
    conn.execute(
        text(
            "UPDATE corpus.content_items SET type_attrs = type_attrs || "
            '\'{"podcast_ns": {"season": 1}}\'::jsonb, source_attrs = jsonb_set(source_attrs, '
            "'{type_attrs,feed_podcast_ns}', '{\"guid\": \"g\"}'::jsonb) "
            "WHERE natural_id = 'item:p2'"
        )
    )
    conn.commit()
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    sync_episode(meta, None)
    row = _row(conn, "content_items", "item:p2")
    assert row["type_attrs"]["podcast_ns"] == {"season": 1}
    assert row["source_attrs"]["type_attrs"]["feed_podcast_ns"] == {"guid": "g"}
    conn.rollback()
    _metadata(tmp_path, "item:p2", _doc("item:p2", podcast_ns={"season": 2}))
    sync_episode(meta, None)
    assert _row(conn, "content_items", "item:p2")["type_attrs"]["podcast_ns"] == {"season": 2}


def test_outside_rows_the_metadata_replaces_the_stored_type_attrs(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta = _metadata(tmp_path, "item:p3")
    sync_episode(meta, None)
    conn.execute(
        text(
            "UPDATE corpus.content_items SET type_attrs = type_attrs || "
            "'{\"podcast_ns\": {\"season\": 1}}'::jsonb WHERE natural_id = 'item:p3'"
        )
    )
    conn.commit()
    sync_episode(meta, None)
    assert "podcast_ns" not in _row(conn, "content_items", "item:p3")["type_attrs"]


def test_under_rows_a_deferred_entry_kept_before_written_was_recorded_replaces_no_stored_row(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    meta = _migrated_bridge(conn, tmp_path)
    run = tmp_path / "run_1"
    run.mkdir()
    (run / corpus_writer.DEFERRED_FILE).write_text(
        json.dumps({"metadata": str(meta), "transcript": None, "change_kind": RETRANSCRIBED})
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    corpus_writer.retry_deferred(str(tmp_path))
    assert _bridge_of(conn, "item:b2") == _BRIDGE_ROW


def test_under_rows_a_deferred_item_with_no_row_yet_is_written_from_its_files(
    pipeline_db: None, rows_served: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    meta = _metadata(tmp_path, "item:b4")
    _bridge_path(meta).write_text(json.dumps(_BRIDGE_FILE), encoding="utf-8")
    run = tmp_path / "run_1"
    run.mkdir()
    (run / corpus_writer.DEFERRED_FILE).write_text(
        json.dumps({"metadata": str(meta), "transcript": None, "change_kind": RETRANSCRIBED})
        + "\n",
        encoding="utf-8",
    )
    corpus_writer.retry_deferred(str(tmp_path))
    assert _bridge_of(conn, "item:b4") == _BRIDGE_FILE


def _item_with_evidence(db: Connection, tmp_path: Path) -> tuple[Path, Path]:  # noqa: F811
    """An episode with a transcript document, one insight and one evidence span on it, and a GI
    file beside it that this test's runs did not write."""
    meta = _metadata(tmp_path, "item:g3")
    sync_episode(meta, _write(tmp_path, BASE + ".txt", "Hello.\n"))
    gi = meta.with_name(meta.name.replace(".metadata.json", ".gi.json"))
    gi.write_text("{}", encoding="utf-8")
    on_doc = (
        "FROM corpus.documents d JOIN corpus.content_items i USING (item_id) "
        "WHERE i.natural_id = 'item:g3' LIMIT 1"
    )
    db.execute(
        text(
            "INSERT INTO corpus.insights (natural_id, item_id, document_id, insight_type, rank, "
            "routing_tag, text_origin, text) SELECT 'insight:g3', d.item_id, d.document_id, "
            f"'claim', 1, 'surface', 'authored', 'x' {on_doc}"
        )
    )
    db.execute(
        text(
            "INSERT INTO corpus.evidence (natural_id, item_id, document_id, start_seq, "
            "start_offset, end_seq, end_offset, text) SELECT 'quote:g3', d.item_id, "
            f"d.document_id, 0, 0, 0, 5, 'Hello' {on_doc}"
        )
    )
    db.commit()
    return meta, gi


def _evidence_state(db: Connection) -> dict:
    return {
        table: [
            tuple(r)
            for r in db.execute(text(f"SELECT * FROM corpus.{table} ORDER BY 1")).all()  # nosec
        ]
        for table in ("documents", "segments", "insights", "evidence")
    }


def test_under_rows_replacing_a_transcript_while_gi_rows_are_kept_refuses_the_item(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A relabel or repunctuate reprocess changes the body: replacing the document clears the
    evidence cut from it, and only a GI file of this run's could write it back."""
    meta, _gi = _item_with_evidence(conn, tmp_path)
    before = _evidence_state(conn)
    conn.rollback()
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    corpus_writer.OUTCOMES.clear()
    changed = _write(tmp_path, BASE + ".txt", "Hello, renamed.\n")
    with caplog.at_level("WARNING", logger=corpus_writer.logger.name):
        assert sync_episode(meta, changed, written=[changed]) == "refused"
    assert corpus_writer.OUTCOMES["refused"] == 1
    assert any("insights would lose their evidence" in r.getMessage() for r in caplog.records)
    assert _evidence_state(conn) == before
    conn.rollback()
    monkeypatch.setenv(corpus_writer.ENV_STRICT, "1")
    with pytest.raises(corpus_writer.SyncFailed, match="insights would lose their evidence"):
        sync_episode(meta, changed, written=[changed])


def test_under_rows_replacing_a_transcript_with_a_gi_file_of_this_runs_replaces_it(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    from podcast_scraper import stage_hooks

    meta, gi = _item_with_evidence(conn, tmp_path)
    seen: list = []

    def hooks(meta: Path, gi_path: Path | None, kg_path: Path | None) -> list[str]:
        seen.append(gi_path)
        return ["written"]

    monkeypatch.setattr(stage_hooks, "artifact_rows", hooks)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    changed = _write(tmp_path, BASE + ".txt", "Hello, renamed.\n")
    assert sync_episode(meta, changed, written=[gi, changed]) == "replaced"
    assert seen == [gi]


def test_under_rows_a_deferred_entry_whose_run_wrote_gi_gives_the_hooks_its_file(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    from podcast_scraper import stage_hooks

    meta, gi = _item_with_evidence(conn, tmp_path)
    seen: list = []

    def hooks(meta: Path, gi_path: Path | None, kg_path: Path | None) -> list[str]:
        seen.append(gi_path)
        return ["written"]

    monkeypatch.setattr(stage_hooks, "artifact_rows", hooks)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    run = tmp_path / "run_1"
    run.mkdir()
    (run / corpus_writer.DEFERRED_FILE).write_text(
        json.dumps(
            {
                "metadata": str(meta),
                "transcript": None,
                "change_kind": RETRANSCRIBED,
                "written": [str(gi)],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert corpus_writer.retry_deferred(str(tmp_path)) == 0
    assert seen == [gi]


def _gi_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper import stage_hooks

    monkeypatch.setattr(stage_hooks, "artifact_rows", lambda meta, gi, kg: ["written"])


def test_under_rows_a_transcript_file_this_run_did_not_write_never_replaces_the_stored_rows(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    """A rows migration changes a stored item's transcript rows and leaves its files as they were
    (0082 cuts ads from rows only). A later run that rewrites the item's GI and none of its
    transcripts must not rebuild the rows from those older files: that would undo the migration."""
    meta, gi = _item_with_evidence(conn, tmp_path)
    stale = _write(tmp_path, BASE + ".txt", "Hello, before the migration.\n")
    before = _evidence_state(conn)
    conn.rollback()
    _gi_hooks(monkeypatch)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    assert sync_episode(meta, stale, written=[gi]) != "replaced"
    assert _evidence_state(conn) == before


def test_under_rows_a_deferred_entry_that_wrote_no_transcript_never_replaces_the_stored_rows(
    pipeline_db: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
    meta, gi = _item_with_evidence(conn, tmp_path)
    stale = _write(tmp_path, BASE + ".txt", "Hello, before the migration.\n")
    before = _evidence_state(conn)
    conn.rollback()
    _gi_hooks(monkeypatch)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    run = tmp_path / "run_1"
    run.mkdir()
    (run / corpus_writer.DEFERRED_FILE).write_text(
        json.dumps(
            {
                "metadata": str(meta),
                "transcript": str(stale),
                "change_kind": RETRANSCRIBED,
                "written": [str(gi)],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    corpus_writer.retry_deferred(str(tmp_path))
    assert _evidence_state(conn) == before


def test_under_rows_a_news_items_mineable_false_clears_when_its_metadata_stops_stating_it(
    pipeline_db: None,
    news_registry: None,
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a rows migration's keys (ROWS_MIGRATION_KEYS) outlive the metadata; ``mineable`` is
    stored only while false, so its absence is the metadata saying the item is mineable."""
    meta, body = _news_item(tmp_path, mineable=False)
    sync_episode(meta, body)
    assert _row(conn, "content_items", "item:news_article:0001")["type_attrs"]["mineable"] is False
    conn.rollback()
    meta, body = _news_item(tmp_path)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    sync_episode(meta, body)
    assert "mineable" not in _row(conn, "content_items", "item:news_article:0001")["type_attrs"]


def test_a_migration_key_survives_a_new_row_that_lacks_its_parent_mapping() -> None:
    """The metadata yields source_attrs with no type_attrs: the stored 0063 key is put back with
    the mapping it sits in, not dropped."""
    stored = {"source_attrs": {"type_attrs": {"feed_podcast_ns": {"guid": "g"}}}, "type_attrs": {}}
    wanted: dict = {"source_attrs": {"title": "t"}, "type_attrs": {}}
    corpus_writer._keep_migration_keys(stored, wanted)
    assert wanted["source_attrs"] == {
        "title": "t",
        "type_attrs": {"feed_podcast_ns": {"guid": "g"}},
    }


def test_a_migration_key_is_not_put_under_a_level_the_metadata_states_as_no_mapping() -> None:
    stored = {"source_attrs": {"type_attrs": {"feed_podcast_ns": {"guid": "g"}}}}
    wanted: dict = {"source_attrs": {"type_attrs": "stated"}}
    corpus_writer._keep_migration_keys(stored, wanted)
    assert wanted == {"source_attrs": {"type_attrs": "stated"}}
