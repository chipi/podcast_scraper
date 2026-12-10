"""A new item takes its source's audience when it is inserted, not the column's default (RFC-138 §2;
database's review, 2026-12-10): the nightly's next episode of a public show is public, of a show
in review, in review. Updates never write ``audience``, so a re-upsert never flips it."""

from __future__ import annotations

import json
from typing import Any, Iterator, Literal

import pytest
from sqlalchemy import create_engine, select, text, update
from sqlalchemy.engine import Connection

from podcast_scraper import content_types
from podcast_scraper.db import audience
from podcast_scraper.db.corpus_writer import _registry, ensure_source, upsert_item
from podcast_scraper.db.importers.corpus_items import _source_id, _upsert_item, UnlistedSource
from podcast_scraper.db.schema import content_items, sources
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.rss.feeds_spec import RssFeedEntry
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url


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


def _doc(feed_id: str, episode_id: str) -> dict[str, Any]:
    return {
        "feed": {"feed_id": feed_id, "title": "Show"},
        "episode": {"episode_id": episode_id, "title": episode_id, "published_date": "2024-01-02"},
    }


def _set_source(conn: Connection, source_id: int, audience: str) -> None:
    conn.execute(update(sources).where(sources.c.source_id == source_id).values(audience=audience))


def _item_audience(conn: Connection, item_id: int) -> str:
    return str(
        conn.execute(
            select(content_items.c.audience).where(content_items.c.item_id == item_id)
        ).scalar_one()
    )


@pytest.mark.parametrize("audience", ["public", "review"])
def test_the_writers_new_item_takes_its_sources_audience(conn: Connection, audience: str) -> None:
    first = _doc("aud-feed", "e1")
    source_id = ensure_source(conn, first)
    _set_source(conn, source_id, audience)
    item_id = upsert_item(conn, _doc("aud-feed", "e2"), source_id, metadata_relpath="m/e2.json")
    assert _item_audience(conn, item_id) == audience


def test_a_new_source_is_in_review_until_the_sync_reaches_it(conn: Connection) -> None:
    source_id = ensure_source(conn, _doc("aud-new", "e1"))
    assert (
        conn.execute(
            select(sources.c.audience).where(sources.c.source_id == source_id)
        ).scalar_one()
        == "review"
    )


def test_a_writers_re_upsert_keeps_the_items_audience(conn: Connection) -> None:
    doc = _doc("aud-keep", "e1")
    source_id = ensure_source(conn, doc)
    _set_source(conn, source_id, "public")
    item_id = upsert_item(conn, doc, source_id, metadata_relpath="m/e1.json")
    conn.execute(
        update(content_items).where(content_items.c.item_id == item_id).values(audience="review")
    )
    again = upsert_item(
        conn,
        {**doc, "episode": {**doc["episode"], "title": "renamed"}},
        source_id,
        metadata_relpath="m/e1.json",
    )
    assert again == item_id and _item_audience(conn, item_id) == "review"


@pytest.mark.parametrize("audience", ["public", "review"])
def test_the_importers_new_item_takes_its_sources_audience(conn: Connection, audience: str) -> None:
    source_id, _ = _source_id(
        conn,
        {"natural_id": "podcast:aud-import", "content_type": "podcast_episode", "title": "S"},
        unlisted="review",
    )
    _set_source(conn, source_id, audience)
    item_id = _upsert_item(
        conn,
        {
            "natural_id": "aud-import-1",
            "slug": "aud-import-1",
            "source_id": source_id,
            "external_item_id": "aud-import-1",
            "content_type": "podcast_episode",
            "title": "T",
        },
    )
    assert _item_audience(conn, item_id) == audience


def test_the_importers_re_import_ignores_the_audience(conn: Connection) -> None:
    """The refuse-on-differ compares the row's own columns; audience is not one of them."""
    source_id, _ = _source_id(
        conn,
        {"natural_id": "podcast:aud-reimport", "content_type": "podcast_episode", "title": "S"},
        unlisted="review",
    )
    row = {
        "natural_id": "aud-reimport-1",
        "slug": "aud-reimport-1",
        "source_id": source_id,
        "external_item_id": "aud-reimport-1",
        "content_type": "podcast_episode",
        "title": "T",
    }
    item_id = _upsert_item(conn, row)
    conn.execute(
        text("UPDATE corpus.content_items SET audience = 'public' WHERE item_id = :i"),
        {"i": item_id},
    )
    assert _upsert_item(conn, dict(row)) == item_id


_FEED = "https://declared.example/feed.xml"


@pytest.fixture
def declared() -> Iterator[None]:
    yield
    audience.declare([])


def _feed_doc(url: str, episode_id: str) -> dict[str, Any]:
    return _doc(generate_feed_id(url), episode_id)


def _source_audience(conn: Connection, source_id: int) -> str:
    return str(
        conn.execute(
            select(sources.c.audience).where(sources.c.source_id == source_id)
        ).scalar_one()
    )


@pytest.mark.parametrize("stated", ["public", "review"])
def test_a_first_run_writes_the_source_and_items_as_its_entry_says(
    conn: Connection, declared: None, stated: Literal["public", "review"]
) -> None:
    """database's review, 2026-12-10: an entry the operator published before its first run (or an
    existing show re-added) must not land in review and wait a day for the next sync."""
    audience.declare([RssFeedEntry(url=_FEED, audience=stated)])
    doc = _feed_doc(_FEED, "e1")
    source_id = ensure_source(conn, doc)
    item_id = upsert_item(conn, doc, source_id, metadata_relpath="m/e1.json")
    assert (_source_audience(conn, source_id), _item_audience(conn, item_id)) == (stated, stated)


def test_a_first_run_of_an_entry_without_an_audience_writes_review(
    conn: Connection, declared: None
) -> None:
    audience.declare([RssFeedEntry(url=_FEED)])
    source_id = ensure_source(conn, _feed_doc(_FEED, "e1"))
    assert _source_audience(conn, source_id) == "review"


def test_a_declaration_never_changes_a_stored_source(conn: Connection, declared: None) -> None:
    """The run start's sync moves stored rows; the insert only names a new one."""
    source_id = ensure_source(conn, _feed_doc(_FEED, "e1"))
    audience.declare([RssFeedEntry(url=_FEED, audience="public")])
    assert ensure_source(conn, _feed_doc(_FEED, "e2")) == source_id
    assert _source_audience(conn, source_id) == "review"


def test_a_first_news_run_writes_its_source_as_its_entry_says(
    conn: Connection, declared: None
) -> None:
    url = "https://declared-news.example/rss"
    ctype = content_types.content_type("news_article")
    audience.declare([RssFeedEntry(url=url, audience="public", content_type="news_article")])
    doc = {
        "content_type": "news_article",
        "item_id": "news-1",
        "source_id": content_types.source_id(ctype, url),
        "title": "A story",
        "url": "https://declared-news.example/a-story",
    }
    source_id = ensure_source(conn, doc, registry=_registry())
    assert _source_audience(conn, source_id) == "public"


_IMPORTED = {"natural_id": "podcast:aud-imported", "content_type": "podcast_episode", "title": "S"}


def test_the_importer_refuses_a_new_source_no_entry_names_without_unlisted(
    conn: Connection, declared: None
) -> None:
    with pytest.raises(UnlistedSource, match=r"--feeds-spec.*--unlisted public\|review"):
        _source_id(conn, dict(_IMPORTED), unlisted=None)
    named = sources.c.natural_id == _IMPORTED["natural_id"]
    assert conn.execute(select(sources.c.source_id).where(named)).first() is None


def test_the_importers_unlisted_review_puts_a_new_source_no_entry_names_in_review(
    conn: Connection, declared: None
) -> None:
    source_id, _ = _source_id(conn, dict(_IMPORTED), unlisted="review")
    assert _source_audience(conn, source_id) == "review"


def test_the_importers_new_source_takes_its_declared_entrys_audience_with_no_unlisted(
    conn: Connection, declared: None
) -> None:
    audience.declare([RssFeedEntry(url=_FEED, audience="public")])
    source_id, _ = _source_id(
        conn, {**_IMPORTED, "raw_feed_id": generate_feed_id(_FEED)}, unlisted=None
    )
    assert _source_audience(conn, source_id) == "public"


def test_the_importers_unlisted_audience_names_a_source_no_entry_states(
    conn: Connection, declared: None
) -> None:
    source_id, _ = _source_id(conn, dict(_IMPORTED), unlisted="public")
    assert _source_audience(conn, source_id) == "public"


def test_each_bundle_from_rows_carries_its_items_audience(conn: Connection) -> None:
    from pathlib import Path

    from podcast_scraper.enrichment.rows_inputs import bundles_from_rows

    stems = {}
    for feed, stated in (("aud-bundle-pub", "public"), ("aud-bundle-rev", "review")):
        doc = _doc(feed, f"{feed}-e1")
        source_id = ensure_source(conn, doc)
        _set_source(conn, source_id, stated)
        item_id = upsert_item(conn, doc, source_id, metadata_relpath=f"{feed}/e1.metadata.json")
        stems[item_id] = stated
    got = {
        b.item_id: b.audience
        for b in bundles_from_rows(Path("."), conn, viewer=Viewer.ADMIN)
        if b.item_id in stems
    }
    assert got == stems


def test_a_seeded_entity_cursor_covers_the_public_episodes_only(conn: Connection) -> None:
    """The cursor the executor compares the entity enrichers' public inputs with (RFC-138 §4):
    seeded over every served episode, a review one would read as removed on the next run."""
    from podcast_scraper.db import enrichment_rows

    episodes = {}
    for feed, stated in (("aud-cursor-pub", "public"), ("aud-cursor-rev", "review")):
        doc = _doc(feed, f"{feed}-e1")
        source_id = ensure_source(conn, doc)
        _set_source(conn, source_id, stated)
        upsert_item(conn, doc, source_id, metadata_relpath=f"{feed}/e1.metadata.json")
        episodes[f"{feed}-e1"] = stated
    conn.execute(
        text(
            "INSERT INTO corpus.enrichment_builds (enricher_id, enricher_version, state)"
            " VALUES ('person_web', '1.0.0', 'published')"
        )
    )
    enrichment_rows._seed_cursors(
        conn, enrichment_rows.InputsSeeded(written={}, overwritten={}), replace=True
    )
    cursor = conn.execute(
        text("SELECT value FROM corpus.corpus_meta WHERE key = 'enrichment_cursor:person_web'")
    ).scalar_one()
    seeded = json.loads(cursor) if isinstance(cursor, str) else cursor
    assert {e for e in seeded["fingerprints"] if e in episodes} == {"aud-cursor-pub-e1"}
