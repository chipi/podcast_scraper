"""The sync from feeds.spec to the rows (RFC-138 §2): each entry's audience onto its source row and
that source's items. An entry without one keeps what is stored (the operator's amendment to Q8);
a source with no entry keeps what is stored; a dry run reports and writes nothing."""

from __future__ import annotations

from typing import Any, Iterator, Literal

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.engine import Connection

from podcast_scraper import content_types
from podcast_scraper.db import audience
from podcast_scraper.db.schema import content_items, sources
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.rss.feeds_spec import RssFeedEntry
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url

_SHOW = "https://show.example/feed.xml"
_NEWS = "https://news.example/rss"


@pytest.fixture
def conn() -> Iterator[Connection]:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        transaction = connection.begin()
        yield connection
        transaction.rollback()
    engine.dispose()


def _show(conn: Connection, url: str, stored: str, items: int = 2) -> int:
    source_id: int = conn.execute(
        insert(sources)
        .values(
            natural_id=f"podcast:{url}",
            raw_feed_id=generate_feed_id(url),
            content_type="podcast_episode",
            title="S",
            audience=stored,
        )
        .returning(sources.c.source_id)
    ).scalar_one()
    _items(conn, source_id, f"{url}#", items, stored)
    return source_id


def _news(conn: Connection, url: str, stored: str) -> int:
    ctype = content_types.content_type("news_article")
    source_id: int = conn.execute(
        insert(sources)
        .values(
            natural_id=content_types.source_id(ctype, url),
            content_type="news_article",
            title="N",
            audience=stored,
        )
        .returning(sources.c.source_id)
    ).scalar_one()
    _items(conn, source_id, f"{url}#", 1, stored, content_type="news_article")
    return source_id


def _items(
    conn: Connection,
    source_id: int,
    prefix: str,
    n: int,
    stored: str,
    content_type: str = "podcast_episode",
) -> None:
    for i in range(n):
        key = f"{prefix}{i}"
        conn.execute(
            insert(content_items).values(
                natural_id=key,
                slug=key,
                source_id=source_id,
                external_item_id=key,
                content_type=content_type,
                title="T",
                audience=stored,
            )
        )


def _state(conn: Connection, source_id: int) -> tuple[str, list[str]]:
    source = conn.execute(
        select(sources.c.audience).where(sources.c.source_id == source_id)
    ).scalar_one()
    items = conn.execute(
        select(content_items.c.audience)
        .where(content_items.c.source_id == source_id)
        .order_by(content_items.c.item_id)
    ).scalars()
    return source, list(items)


def _entry(
    url: str, audience_: Literal["public", "review"] | None = None, **kw: Any
) -> RssFeedEntry:
    return RssFeedEntry(url=url, audience=audience_, **kw)


def test_an_entry_moves_its_source_and_every_item(conn: Connection) -> None:
    show = _show(conn, _SHOW, "public")
    report = audience.sync(conn, [_entry(_SHOW, "review")])
    assert _state(conn, show) == ("review", ["review", "review"])
    assert [(c.url, c.before, c.after, c.items) for c in report.changed] == [
        (_SHOW, "public", "review", 2)
    ]


def test_a_news_entry_reaches_its_source_by_its_url(conn: Connection) -> None:
    news = _news(conn, _NEWS, "review")
    audience.sync(conn, [_entry(_NEWS, "public", content_type="news_article")])
    assert _state(conn, news) == ("public", ["public"])


def test_an_entry_without_an_audience_keeps_what_is_stored(conn: Connection) -> None:
    show = _show(conn, _SHOW, "public")
    report = audience.sync(conn, [_entry(_SHOW)])
    assert _state(conn, show) == ("public", ["public", "public"])
    assert report.changed == [] and report.unstated == [_SHOW]


def test_a_source_with_no_entry_keeps_what_is_stored(conn: Connection) -> None:
    show = _show(conn, _SHOW, "review")
    audience.sync(conn, [_entry("https://other.example/feed.xml", "public")])
    assert _state(conn, show) == ("review", ["review", "review"])


def test_an_item_old_code_wrote_review_on_a_public_show_is_public_after_one_sync(
    conn: Connection,
) -> None:
    """RFC-138 §2: an item's audience is its show's, denormalised (database, 2026-12-11). Batch 2's
    writer names none, so an episode it writes after a rollback takes the column's ``review`` on a
    public show; the next sync brings it in line whatever the spec states for that entry."""
    show = _show(conn, _SHOW, "public")
    _items(conn, show, "rollback#", 1, "review")
    report = audience.sync(conn, [_entry(_SHOW)])
    assert _state(conn, show) == ("public", ["public", "public", "public"])
    assert report.realigned == 1 and report.changed == []


def test_a_review_show_s_stray_public_item_is_hidden_by_the_sync(conn: Connection) -> None:
    show = _show(conn, _SHOW, "review")
    _items(conn, show, "stray#", 1, "public")
    report = audience.sync(conn, [])
    assert _state(conn, show) == ("review", ["review", "review", "review"])
    assert report.realigned == 1


def test_a_dry_run_counts_the_items_to_realign_and_moves_none(conn: Connection) -> None:
    show = _show(conn, _SHOW, "public")
    _items(conn, show, "rollback#", 2, "review")
    report = audience.sync(conn, [], dry_run=True)
    assert _state(conn, show) == ("public", ["public", "public", "review", "review"])
    assert report.realigned == 2


def test_items_in_line_with_their_source_realign_nothing(conn: Connection) -> None:
    _show(conn, _SHOW, "public")
    _show(conn, "https://other.example/feed.xml", "review")
    assert audience.sync(conn, [_entry(_SHOW)]).realigned == 0


def test_an_entry_with_no_rows_yet_is_reported_and_writes_nothing(conn: Connection) -> None:
    report = audience.sync(conn, [_entry(_SHOW, "public")])
    assert report.changed == [] and report.not_ingested == [_SHOW]


def test_an_item_that_disagrees_with_its_source_is_brought_in_line(conn: Connection) -> None:
    show = _show(conn, _SHOW, "public")
    _items(conn, show, "late#", 1, "review")
    report = audience.sync(conn, [_entry(_SHOW, "public")])
    assert _state(conn, show) == ("public", ["public", "public", "public"])
    assert [(c.before, c.after, c.items) for c in report.changed] == [("public", "public", 1)]


def test_a_dry_run_reports_and_writes_nothing(conn: Connection) -> None:
    show = _show(conn, _SHOW, "public")
    report = audience.sync(conn, [_entry(_SHOW, "review")], dry_run=True)
    assert _state(conn, show) == ("public", ["public", "public"])
    assert [(c.before, c.after, c.items) for c in report.changed] == [("public", "review", 2)]


def test_a_second_sync_changes_nothing(conn: Connection) -> None:
    _show(conn, _SHOW, "public")
    audience.sync(conn, [_entry(_SHOW, "review")])
    assert audience.sync(conn, [_entry(_SHOW, "review")]).changed == []


def test_a_run_without_a_pipeline_database_syncs_nothing(monkeypatch) -> None:
    from podcast_scraper.db import settings

    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: False)
    called = []
    monkeypatch.setattr(audience, "sync", lambda *a, **k: called.append(1))
    assert audience.sync_at_run_start([_entry(_SHOW, "review")]) is None
    assert called == []


def test_a_failed_run_start_sync_is_logged_and_the_run_goes_on(monkeypatch, caplog) -> None:
    from podcast_scraper.db import engines, settings

    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: True)

    def broken() -> object:
        raise RuntimeError("database down")

    monkeypatch.setattr(engines, "pipeline_rw_engine", broken)
    assert audience.sync_at_run_start([_entry(_SHOW, "review")]) is None
    assert "audience sync: failed" in caplog.text


def test_a_run_start_sync_that_moves_an_audience_bumps_the_corpus_revision(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Who sees an item is what the projections and the catalog token count (batch 3 item 43):
    a change of audience is a change of what is served, as the audience route already bumps for
    it, and a projections build whose inputs look unchanged would be skipped. An unchanged sync
    bumps nothing."""
    from contextlib import contextmanager

    from podcast_scraper.db import engines, settings
    from podcast_scraper.db.schema import corpus_revision

    class _InTest:
        @contextmanager
        def begin(self) -> Iterator[Connection]:
            yield conn

    def revision() -> int:
        return int(conn.execute(select(corpus_revision.c.revision)).scalar_one())

    _show(conn, _SHOW, "review")
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: True)
    monkeypatch.setattr(engines, "pipeline_rw_engine", lambda: _InTest())
    try:
        before = revision()
        assert audience.sync_at_run_start([_entry(_SHOW, "public")]) is not None
        assert revision() == before + 1
        assert audience.sync_at_run_start([_entry(_SHOW, "public")]) is not None
        assert revision() == before + 1
    finally:
        audience.declare([])


def test_a_run_start_sync_realigns_a_rollbacks_review_item_and_bumps_the_revision(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Database's rollback case (rb-old-1 on public source 52): one run-start sync, with the
    entry stating nothing, makes the episode public, and the catalog token sees it."""
    from contextlib import contextmanager

    from podcast_scraper.db import engines, settings
    from podcast_scraper.db.schema import corpus_revision

    class _InTest:
        @contextmanager
        def begin(self) -> Iterator[Connection]:
            yield conn

    show = _show(conn, _SHOW, "public", items=1)
    _items(conn, show, "rb-old-", 1, "review")
    before = int(conn.execute(select(corpus_revision.c.revision)).scalar_one())
    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: True)
    monkeypatch.setattr(engines, "pipeline_rw_engine", lambda: _InTest())
    try:
        report = audience.sync_at_run_start([_entry(_SHOW)])
    finally:
        audience.declare([])
    assert report is not None and report.realigned == 1
    assert _state(conn, show) == ("public", ["public", "public"])
    assert int(conn.execute(select(corpus_revision.c.revision)).scalar_one()) == before + 1


def test_the_run_start_declares_the_entries_for_the_runs_new_sources(monkeypatch) -> None:
    from podcast_scraper.db import settings

    monkeypatch.setattr(settings, "pipeline_is_configured", lambda: False)
    try:
        audience.sync_at_run_start([_entry(_SHOW, "public"), _entry(_NEWS)])
        assert audience.declared_for({"raw_feed_id": generate_feed_id(_SHOW)}) == "public"
        assert audience.declared_for({"raw_feed_id": generate_feed_id(_NEWS)}) is None
    finally:
        audience.declare([])


def _import_args(**kw: object):
    import argparse

    return argparse.Namespace(**{"feeds_spec": None, "unlisted": "review", **kw})


def test_import_corpus_declares_the_roots_spec(tmp_path) -> None:
    import logging

    from podcast_scraper.db.cli_handlers import _declare_import_audiences

    (tmp_path / "feeds.spec.yaml").write_text(f"feeds:\n  - url: {_SHOW}\n    audience: public\n")
    try:
        assert _declare_import_audiences(_import_args(), tmp_path, logging.getLogger("t"))
        assert audience.declared_for({"raw_feed_id": generate_feed_id(_SHOW)}) == "public"
    finally:
        audience.declare([])


def test_import_corpus_refuses_a_named_spec_it_cannot_read(tmp_path) -> None:
    import logging

    from podcast_scraper.db.cli_handlers import _declare_import_audiences

    missing = tmp_path / "nope.yaml"
    assert not _declare_import_audiences(
        _import_args(feeds_spec=missing), tmp_path, logging.getLogger("t")
    )
