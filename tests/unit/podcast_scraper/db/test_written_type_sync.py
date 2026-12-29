"""A registered written type's item syncs as its own kind (batch 4 item A33, #2830).

The text-in path writes a third type's item as a podcast's, its metadata episode-shaped with
``content_type`` first and its body under ``transcripts/``. ``sync_rows`` writes its document as
the type's declared primary kind, cut as written text, under the type's version policy, and none of
a podcast's audio rows. Podcast and news keep their own paths (their tests are unchanged).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper.db.corpus_writer import sync_episode
from podcast_scraper.db.schema import (
    content_items,
    documents,
    podcast_ad_maps,
    podcast_word_timings,
)
from tests.unit.podcast_scraper.db.test_corpus_writer import (  # noqa: F401
    _doc,
    _segment_texts,
    pipeline_db,
)
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_declared_documents import _filing, _installed, FILINGS

BODY = "First paragraph.\n\nSecond paragraph.\n"
NATURAL_ID = "item:test_filing:0001"


def _filing_item(root: Path, body: str = BODY) -> tuple[Path, Path]:
    """A filing as the text-in path writes it: episode-shaped metadata stating its type, the body
    under ``transcripts/``, in a source run."""
    run = root / "sources" / FILINGS / "example" / "run_20261226-060000"
    (run / "metadata").mkdir(parents=True, exist_ok=True)
    (run / "transcripts").mkdir(exist_ok=True)
    body_path = run / "transcripts" / "0001 - A filing.txt"
    body_path.write_text(body, encoding="utf-8")
    doc: dict[str, Any] = {"content_type": FILINGS, **_doc(NATURAL_ID, title="A filing")}
    meta = run / "metadata" / "0001 - A filing.metadata.json"
    meta.write_text(json.dumps(doc), encoding="utf-8")
    return meta, body_path


def _item_id(db: Connection) -> int:
    found: int = db.execute(
        select(content_items.c.item_id).where(content_items.c.natural_id == NATURAL_ID)
    ).scalar_one()
    return found


def _documents(db: Connection, item: int) -> list[tuple]:
    return [
        tuple(r)
        for r in db.execute(
            select(
                documents.c.kind,
                documents.c.variant,
                documents.c.version,
                documents.c.change_kind,
                documents.c.supersedes_id.is_not(None),
            )
            .where(documents.c.item_id == item)
            .order_by(documents.c.document_id)
        )
    ]


def test_a_written_types_item_is_written_as_its_declared_primary_kind(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    with _installed(_filing()):
        meta, body = _filing_item(tmp_path)
        assert sync_episode(meta, body) == "written"
    item = _item_id(conn)
    assert conn.execute(
        select(content_items.c.content_type).where(content_items.c.item_id == item)
    ).scalar_one() == (FILINGS)
    assert _documents(conn, item) == [("primary", "raw", 1, "created", False)]
    document_id = conn.execute(
        select(documents.c.document_id).where(documents.c.item_id == item)
    ).scalar_one()
    # Cut as written text, as a news article is: one segment per paragraph, separators kept.
    assert _segment_texts(conn, item, document_id) == [
        "First paragraph.\n\n",
        "Second paragraph.\n",
    ]
    # A body is not a transcript (a news item's is False too).
    assert (
        conn.execute(
            select(content_items.c.has_transcript).where(content_items.c.item_id == item)
        ).scalar_one()
        is False
    )


def test_a_changed_body_of_a_versioned_written_type_is_a_later_version(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    with _installed(_filing()):
        meta, body = _filing_item(tmp_path)
        assert sync_episode(meta, body) == "written"
        body.write_text("A revised paragraph.\n", encoding="utf-8")
        assert sync_episode(meta, body, written=[body]) == "superseded"
    assert _documents(conn, _item_id(conn)) == [
        ("primary", "raw", 1, "created", False),
        ("primary", "raw", 2, "updated", True),
    ]


def test_a_written_type_that_keeps_no_versions_replaces_its_document_in_place(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    with _installed(_filing(keeps_versions=False)):
        meta, body = _filing_item(tmp_path)
        assert sync_episode(meta, body) == "written"
        body.write_text("A revised paragraph.\n", encoding="utf-8")
        sync_episode(meta, body)
    rows = _documents(conn, _item_id(conn))
    assert [(kind, variant, superseded) for kind, variant, _v, _c, superseded in rows] == [
        ("primary", "raw", False)
    ]


def test_a_written_types_item_gets_none_of_a_podcasts_audio_rows(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    with _installed(_filing()):
        meta, body = _filing_item(tmp_path)
        # A word-timing file beside the body: a podcast's would be stored; a filing has no audio.
        body.with_suffix(".segments.json").write_text(
            json.dumps([{"start": 0.0, "end": 1.0, "text": "First paragraph.", "words": []}]),
            encoding="utf-8",
        )
        assert sync_episode(meta, body) == "written"
    item = _item_id(conn)
    for table in (podcast_word_timings, podcast_ad_maps):
        assert conn.execute(select(table).where(table.c.item_id == item)).all() == []


def test_a_timed_third_type_keeps_the_podcast_path(
    pipeline_db: None, conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Only a written type leaves the podcast path: a timed one is synced as a podcast's is, its
    transcript marked as one."""
    from podcast_scraper import content_types as ct

    timed = _filing(text_shape=ct.TIMED, document_kinds=("transcript",), keeps_versions=False)
    with _installed(timed):
        meta, body = _filing_item(tmp_path)
        assert sync_episode(meta, body) == "written"
    item = _item_id(conn)
    assert _documents(conn, item) == [("transcript", "raw", 1, "created", False)]
    assert (
        conn.execute(
            select(content_items.c.has_transcript).where(content_items.c.item_id == item)
        ).scalar_one()
        is True
    )
