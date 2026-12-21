"""0063: the stored shows' and episodes' Podcasting 2.0 blocks, from a snapshot of their feeds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items, corpus_metadata, corpus_revision, sources
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0063_podcasting_tags as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
)
from podcast_scraper.workflow.metadata_generation import generate_episode_id
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.search.test_rows_source import _REGISTRY, _write

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

FEED_URL = "https://feeds.example/show.rss"
NS = 'xmlns:podcast="https://podcastindex.org/namespace/1.0"'
ITUNES = 'xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"'


@pytest.fixture
def engine(url: str) -> Iterator[Engine]:  # noqa: F811
    eng = create_engine(normalize_url(url))
    yield eng
    with eng.begin() as c:
        for table in reversed(corpus_metadata.sorted_tables):
            if table is corpus_revision:
                c.execute(corpus_revision.update().values(revision=0))
            else:
                c.execute(table.delete())
    eng.dispose()


@pytest.fixture
def migrator(engine: Engine) -> Iterator[Engine]:
    made = migrator_engine(worker_database_url())
    yield made
    made.dispose()


def _doc(guid: Optional[str], episode_id: str, title: str) -> Dict[str, Any]:
    doc = _episode(guid=guid, episode_id=episode_id, title=title)
    doc["feed"]["url"] = FEED_URL
    return doc


def _corpus(engine: Engine, root: Path, docs: List[Dict[str, Any]]) -> None:
    for n, doc in enumerate(docs, 1):
        _write(root, f"000{n} - {doc['episode']['title']}", doc, body="Hello there. " * 20)
    with engine.begin() as c:
        report = import_corpus(c, root, registry=_REGISTRY, unlisted="review")
    assert [r for r in report.refused if r[0].startswith("feeds/")] == []


def _feed(channel: str, items: str) -> bytes:
    return (
        f'<?xml version="1.0"?><rss version="2.0" {NS} {ITUNES}><channel><title>A show</title>'
        f"{channel}{items}</channel></rss>"
    ).encode("utf-8")


ITEMS = (
    "<item><title>Listed</title><guid>guid-1</guid>"
    '<podcast:transcript url="https://t.example/1.vtt" type="text/vtt"/>'
    "<itunes:episodeType>full</itunes:episodeType></item>"
    "<item><title>Plain</title><guid>guid-2</guid></item>"
    "<item><title>Not in the corpus</title><guid>guid-9</guid>"
    "<podcast:season>1</podcast:season></item>"
)
CHANNEL = '<podcast:funding url="https://fund.example">Support</podcast:funding>'


def _snapshot(engine: Engine, out: Path, body: bytes, monkeypatch: pytest.MonkeyPatch) -> Path:
    class _Resp:
        content = body

        def close(self) -> None:
            pass

    monkeypatch.setattr("podcast_scraper.rss.downloader.fetch_url", lambda *a, **k: _Resp())
    m.snapshot_feeds(engine, out)
    return out


def _rows(engine: Engine) -> Dict[str, Any]:
    with engine.connect() as c:
        src = c.execute(select(sources.c.type_attrs)).scalars().all()
        items = {
            r.external_item_id: (r.type_attrs, r.source_attrs, r.served, r.slug, r.natural_id)
            for r in c.execute(
                select(
                    content_items.c.external_item_id,
                    content_items.c.type_attrs,
                    content_items.c.source_attrs,
                    content_items.c.served,
                    content_items.c.slug,
                    content_items.c.natural_id,
                )
            )
        }
    return {"sources": src, "items": items}


def _run(migrator: Engine, snap: Path, **kw: Any) -> Any:
    return run_migration(
        migrator, m.PodcastingTagsMigration(), options={"feed_snapshot": str(snap)}, **kw
    )


def test_the_blocks_land_where_the_catalog_reads_them_and_nothing_else_moves(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "corpus"
    _corpus(
        engine,
        root,
        [
            _doc("guid-1", "ep-1", "Listed"),
            _doc("guid-2", "ep-2", "Plain"),
            _doc("guid-3", "ep-3", "Gone"),
        ],
    )
    before = _rows(engine)
    snap = _snapshot(engine, tmp_path / "snap", _feed(CHANNEL, ITEMS), monkeypatch)
    outcome = _run(migrator, snap)
    counts = outcome.result["counts"]
    assert counts["sources_with_channel_tags"] == 1
    assert (counts["items"], counts["items_matched"], counts["items_not_in_feed"]) == (3, 2, 1)
    assert counts["items_with_tags"] == 1  # guid-2 carries nothing; guid-3 is not listed
    assert counts["feed_items_not_in_corpus"] == 1
    after = _rows(engine)

    (src_attrs,) = after["sources"]
    assert src_attrs["feed_podcast_ns"]["fields"]["funding"] == [
        {"url": "https://fund.example", "text": "Support"}
    ]
    listed = after["items"]["guid-1"][0]["podcast_ns"]
    assert listed["fields"]["transcripts"] == [
        {"url": "https://t.example/1.vtt", "type": "text/vtt"}
    ]
    assert listed["fields"]["episode_type"] == "full"
    for ext in ("guid-2", "guid-3"):
        assert "podcast_ns" not in after["items"][ext][0]
    for ext, (attrs, stated, served, slug, natural_id) in after["items"].items():
        b_attrs, b_stated, b_served, b_slug, b_natural = before["items"][ext]
        assert (served, slug, natural_id) == (b_served, b_slug, b_natural)
        assert {k: v for k, v in attrs.items() if k != "podcast_ns"} == b_attrs
        feed_block = stated["type_attrs"].pop("feed_podcast_ns")
        assert feed_block == src_attrs["feed_podcast_ns"]
        assert stated == b_stated
    (b_src,) = before["sources"]
    assert {k: v for k, v in src_attrs.items() if k != "feed_podcast_ns"} == b_src
    assert outcome.result["verify"]["ok"] is True


def test_a_show_with_no_tags_and_an_item_with_none_are_left_alone(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "corpus"
    _corpus(engine, root, [_doc("guid-2", "ep-2", "Plain")])
    before = _rows(engine)
    snap = _snapshot(engine, tmp_path / "snap", _feed("", ITEMS), monkeypatch)
    outcome = _run(migrator, snap)
    assert outcome.result["counts"]["sources_with_channel_tags"] == 0
    assert _rows(engine) == before


def test_an_item_without_a_guid_is_matched_by_the_id_ingest_derives(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    derived = generate_episode_id(FEED_URL, "No guid", None, None, None, None)
    _corpus(engine, tmp_path / "corpus", [_doc(None, derived, "No guid")])
    items = "<item><title>No guid</title><podcast:episode>4</podcast:episode></item>"
    snap = _snapshot(engine, tmp_path / "snap", _feed("", items), monkeypatch)
    outcome = _run(migrator, snap)
    assert outcome.result["counts"]["items_matched"] == 1
    attrs, *_rest = _rows(engine)["items"][derived]
    assert attrs["podcast_ns"]["fields"]["episode"] == {"number": 4.0}


def test_a_second_apply_after_undo_writes_the_same_and_undo_restores_every_row(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _corpus(engine, tmp_path / "corpus", [_doc("guid-1", "ep-1", "Listed")])
    before = _rows(engine)
    snap = _snapshot(engine, tmp_path / "snap", _feed(CHANNEL, ITEMS), monkeypatch)
    _run(migrator, snap)
    applied = _rows(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, snap)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts > 0
    assert _rows(engine) == before
    _run(migrator, snap)
    assert _rows(engine) == applied


def test_a_dry_run_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _corpus(engine, tmp_path / "corpus", [_doc("guid-1", "ep-1", "Listed")])
    before = _rows(engine)
    snap = _snapshot(engine, tmp_path / "snap", _feed(CHANNEL, ITEMS), monkeypatch)
    outcome = _run(migrator, snap, dry_run=True)
    assert outcome.result["counts"]["items_with_tags"] == 1
    assert _rows(engine) == before


def test_the_run_is_refused_without_a_snapshot_with_a_changed_file_or_another_corpus(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _corpus(engine, tmp_path / "corpus", [_doc("guid-1", "ep-1", "Listed")])
    with pytest.raises(RowsRefused, match="--feed-snapshot"):
        run_migration(migrator, m.PodcastingTagsMigration(), options={})
    snap = _snapshot(engine, tmp_path / "snap", _feed(CHANNEL, ITEMS), monkeypatch)
    manifest = json.loads((snap / m.MANIFEST).read_text("utf-8"))
    (entry,) = manifest["sources"].values()
    (snap / entry["file"]).write_bytes(b"<rss/>")
    with pytest.raises(RowsRefused, match="changed since read"):
        _run(migrator, snap)
    other = tmp_path / "other"
    other.mkdir()
    (other / m.MANIFEST).write_text(
        json.dumps({"migration": m.MIGRATION_ID, "sources": {"podcast:elsewhere": {}}}), "utf-8"
    )
    with pytest.raises(RowsRefused, match="names none"):
        _run(migrator, other)
