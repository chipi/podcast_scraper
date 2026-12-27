"""The one-shot import routes an item by its type's declaration (#2830): a written type other than
news gets its first declared document kind, cut as written text, and none of a podcast's audio
rows; a podcast's import is unchanged."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper import content_types as ct
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items, documents, segments
from podcast_scraper.extensions import Extension, use_extensions
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY, _write

FILINGS = "test_imported_filing"
TRANSPORT = ct.Transport(name="test_imported_api", list_items=lambda source, cursor: ([], cursor))
BODY = "A filing opens.\n\nIt names a rate.\n\nIt closes.\n"


def _filing() -> ct.ContentType:
    return ct.ContentType(
        name=FILINGS,
        id_scheme="item",
        stage_profile=ct.StageProfile(name="text", stages=frozenset({"summary", "kg"})),
        default_transport=TRANSPORT.name,
        source_kind="report",
        text_shape=ct.WRITTEN,
        document_kinds=("primary",),
        keeps_versions=True,
    )


def _installed() -> Any:
    return use_extensions(
        [
            Extension(
                name="filings", content_types=lambda: [_filing()], transports=lambda: [TRANSPORT]
            )
        ]
    )


def _documents(conn: Connection) -> list[tuple[str, str]]:  # noqa: F811
    return [
        (str(t), str(k))
        for t, k in conn.execute(
            select(content_items.c.content_type, documents.c.kind).join(
                content_items, content_items.c.item_id == documents.c.item_id
            )
        ).all()
    ]


def test_a_written_types_item_gets_its_declared_kind_cut_as_written_text(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    doc = dict(_episode(), content_type=FILINGS)
    _write(tmp_path, "run_20261101-000000", "0001 - Filing", doc, BODY)
    with _installed():
        report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.refused == []
    assert _documents(conn) == [(FILINGS, "primary")]
    texts = conn.execute(select(segments.c.text).order_by(segments.c.seq)).scalars().all()
    # paragraph_cuts: one segment a paragraph, each keeping its separator.
    assert texts == ["A filing opens.\n\n", "It names a rate.\n\n", "It closes.\n"]
    assert (report.word_timings, report.ad_maps) == (0, 0)
    conn.rollback()


def test_a_podcasts_import_is_unchanged_with_a_written_type_installed(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\nWorld.\n")
    with _installed():
        report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert _documents(conn) == [(ct.PODCAST_EPISODE, "transcript")]
    assert report.segments == 2
    conn.rollback()
