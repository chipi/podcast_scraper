"""The item intents (db.intents): their results, their bounds, and one statement each."""

from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Optional

import pytest
from sqlalchemy import event, insert, select, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.corpus_entities import entity_row, NotAnEntity
from podcast_scraper.db.schema import (
    entities,
    evidence,
    identity_clusters,
    insight_mentions,
    insight_support,
    insights,
    item_entities,
    item_nodes,
    person_roles,
    search_chunks,
    segments,
)
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _build,
    _document,
    _item,
    _source,
    conn,
    url,
)

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)


@contextlib.contextmanager
def _statements(connection: Connection) -> Iterator[list[str]]:
    seen: list[str] = []

    def count(_c: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        seen.append(statement)

    event.listen(connection, "before_cursor_execute", count)
    try:
        yield seen
    finally:
        event.remove(connection, "before_cursor_execute", count)


def test_items_by_key_return_every_served_value_and_run_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn, raw_feed_id="feed-a")
    one = _item(conn, source, "1", served=1)
    two = _item(conn, source, "2", served=0)
    with _statements(conn) as seen:
        by_slug = intents.items_by_slugs(conn, ["slug-1", "slug-2", "slug-x", "slug-1"])
    assert len(seen) == 1
    assert sorted((r["item_id"], r["served"]) for r in by_slug) == [(one, 1), (two, 0)]
    with _statements(conn) as seen:
        by_id = intents.items_by_natural_ids(conn, ["item:2"])
    assert len(seen) == 1 and [r["item_id"] for r in by_id] == [two]
    with _statements(conn) as seen:
        by_pair = intents.items_by_feed_episode(conn, [("feed-a", "ext-1"), ("feed-b", "ext-2")])
    assert len(seen) == 1
    assert [(r["item_id"], r["raw_feed_id"]) for r in by_pair] == [(one, "feed-a")]
    assert "type_attrs" not in by_slug[0]
    conn.rollback()


def test_an_empty_key_list_runs_nothing_and_too_many_keys_are_refused(
    conn: Connection,  # noqa: F811
) -> None:
    with _statements(conn) as seen:
        assert intents.items_by_slugs(conn, []) == []
    assert seen == []
    with pytest.raises(ValueError, match="more than 500"):
        intents.items_by_slugs(conn, [f"s{i}" for i in range(501)])
    with pytest.raises(ValueError, match="between 1 and 200"):
        intents.newest_items(conn, limit=201, viewer=Viewer.ADMIN)


def test_articles_carry_their_source_title_and_url_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn, "source:n", title="The Example Times", content_type="news_article")
    kept = _item(
        conn,
        source,
        "a",
        content_type="news_article",
        served=0,
        published_at=T0,
        type_attrs={"url": "https://www.example.com/a/1", "byline": ["A. Writer"]},
    )
    with _statements(conn) as seen:
        found = intents.articles_by_natural_ids(
            conn, ["item:a", "item:missing"], viewer=Viewer.PUBLIC
        )
    assert len(seen) == 1
    assert found == [
        {
            "item_id": kept,
            "natural_id": "item:a",
            "shown": False,
            "served": False,
            "title": "Episode a",
            "published_at": T0,
            "source_title": "The Example Times",
            "url": "https://www.example.com/a/1",
        }
    ]
    conn.rollback()


def test_a_kept_article_of_a_source_in_review_is_served_but_not_shown_to_the_public(
    conn: Connection,  # noqa: F811
) -> None:
    """RFC-138 §3 and §5: the public is not shown it, and it is not gone either (kept, hidden)."""
    source = _source(
        conn, "source:r", title="Review Times", content_type="news_article", audience="review"
    )
    _item(
        conn,
        source,
        "r",
        content_type="news_article",
        served=1,
        audience="review",
        published_at=T0,
        type_attrs={"url": "https://www.example.com/r/1"},
    )
    public = intents.articles_by_natural_ids(conn, ["item:r"], viewer=Viewer.PUBLIC)
    admin = intents.articles_by_natural_ids(conn, ["item:r"], viewer=Viewer.ADMIN)
    assert [(r["shown"], r["served"]) for r in public] == [(False, True)]
    assert [(r["shown"], r["served"]) for r in admin] == [(True, True)]
    conn.rollback()


def test_newest_items_pages_dated_then_undated_without_repeats(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn)
    other = _source(conn, "source:b")
    old = _item(conn, source, "old", served=1, published_at=T0)
    new = _item(conn, source, "new", served=1, published_at=T0 + timedelta(days=1))
    same = _item(conn, source, "same", served=1, published_at=T0)
    undated = _item(conn, source, "undated", served=1)
    _item(conn, source, "hidden", served=0, published_at=T0 + timedelta(days=2))
    _item(conn, other, "elsewhere", served=1, published_at=T0 + timedelta(days=3))
    order: list[int] = []
    after = None
    while True:
        with _statements(conn) as seen:
            page = intents.newest_items(
                conn, source_ids=[source], after=after, limit=2, viewer=Viewer.ADMIN
            )
        assert len(seen) == 1
        order += [r["item_id"] for r in page]
        if len(page) < 2:
            break
        after = intents.cursor_of(page[-1])
    assert order == [new, max(old, same), min(old, same), undated]
    conn.rollback()


def test_newest_items_of_a_content_type(conn: Connection) -> None:  # noqa: F811
    source = _source(conn)
    podcast = _item(conn, source, "p", served=1, published_at=T0)
    _item(conn, source, "n", served=1, published_at=T0, content_type="news_article")
    found = intents.newest_items(conn, content_type="podcast_episode", viewer=Viewer.ADMIN)
    assert [r["item_id"] for r in found] == [podcast]
    conn.rollback()


def test_catalog_items_are_the_served_items_of_the_types_asked_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn, raw_feed_id="feed-a")
    served = _item(
        conn,
        source,
        "1",
        served=1,
        type_attrs={"metadata_relative_path": "feeds/a/run_1/metadata/x.metadata.json"},
        source_attrs={"title": "A show"},
    )
    _item(conn, source, "2", served=0)
    _item(conn, source, "3", served=1, content_type="news_article")
    with _statements(conn) as seen:
        found = intents.catalog_items(conn, {"podcast_episode"}, viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert [r["item_id"] for r in found] == [served]
    row = found[0]
    assert row["raw_feed_id"] == "feed-a" and row["source_attrs"] == {"title": "A show"}
    assert row["type_attrs"]["metadata_relative_path"].endswith("x.metadata.json")
    assert intents.catalog_items(conn, set(), viewer=Viewer.ADMIN) == []
    conn.rollback()


def test_catalog_items_of_are_the_catalogs_rows_of_those_ids_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn, raw_feed_id="feed-a")
    episode = _item(conn, source, "1", served=1, source_attrs={"title": "A show"})
    unserved = _item(conn, source, "2", served=0)
    news = _item(conn, source, "3", served=1, content_type="news_article")
    _item(conn, source, "4", served=1)
    whole = intents.catalog_items(conn, {"podcast_episode", "news_article"}, viewer=Viewer.ADMIN)
    asked = [news, unserved, 999_999, episode, news]

    with _statements(conn) as seen:
        found = intents.catalog_items_of(conn, asked, viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert found == sorted(
        (r for r in whole if r["item_id"] in set(asked)), key=lambda r: r["item_id"]
    )
    assert [r["item_id"] for r in found] == [episode, news]
    with _statements(conn) as seen:
        assert intents.catalog_items_of(conn, [], viewer=Viewer.ADMIN) == []
    assert seen == []
    conn.rollback()


@pytest.mark.parametrize(
    "reader, key",
    [("catalog_items_of_slugs", "slug"), ("catalog_items_of_natural_ids", "natural_id")],
)
def test_catalog_items_by_a_key_are_the_catalogs_rows_of_those_keys_in_one_statement(
    conn: Connection, reader: str, key: str  # noqa: F811
) -> None:
    """The board summarizer's keyed reads (prod #46): a listener stores episode slugs, a storyline
    names its episodes by natural id. The catalog's rows of those keys, without the catalog."""
    source = _source(conn, raw_feed_id="feed-a")
    episode = _item(conn, source, "1", served=1, source_attrs={"title": "A show"})
    unserved = _item(conn, source, "2", served=0)
    news = _item(conn, source, "3", served=1, content_type="news_article")
    _item(conn, source, "4", served=1)
    whole = intents.catalog_items(conn, {"podcast_episode", "news_article"}, viewer=Viewer.ADMIN)
    of = {r["item_id"]: r for r in whole}
    from podcast_scraper.db.schema import content_items

    column = content_items.c[key]
    by_key = {
        i: conn.execute(select(column).where(content_items.c.item_id == i)).scalar_one()
        for i in (episode, unserved, news)
    }
    asked = [by_key[news], by_key[unserved], "nothing-like-it", by_key[episode], by_key[news]]

    with _statements(conn) as seen:
        found = getattr(intents, reader)(conn, asked, viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert found == [of[episode], of[news]]
    with _statements(conn) as seen:
        assert getattr(intents, reader)(conn, [], viewer=Viewer.ADMIN) == []
    assert seen == []
    conn.rollback()


def test_catalog_items_come_in_item_id_order_after_an_update_moves_a_row(
    conn: Connection,  # noqa: F811
) -> None:
    """Without an ORDER BY the rows come in heap order, and an UPDATE writes the row's new version
    after the others: the first item would then come last."""
    source = _source(conn, raw_feed_id="feed-a")
    ids = [_item(conn, source, str(n), served=1) for n in range(1, 4)]
    conn.execute(
        text("UPDATE corpus.content_items SET title = 'moved' WHERE item_id = :i"), {"i": ids[0]}
    )
    found = intents.catalog_items(conn, {"podcast_episode"}, viewer=Viewer.ADMIN)
    assert [r["item_id"] for r in found] == ids
    conn.rollback()


def test_served_item_ids_come_in_the_files_planes_order(
    conn: Connection,  # noqa: F811
) -> None:
    """Episodes by their metadata's corpus path, compared as Python compares the sorted KG paths
    (byte order, so ``B`` before ``a``); then news, which keeps no path, by its source's natural
    id, ``ingested_at`` and ``external_item_id``; ``item_id`` last."""
    feed = _source(conn, raw_feed_id="feed-a")
    rel = "feeds/{}/run_1/metadata/x.metadata.json"
    ep_a = _item(conn, feed, "1", served=1, type_attrs={"metadata_relative_path": rel.format("a")})
    ep_b = _item(conn, feed, "2", served=1, type_attrs={"metadata_relative_path": rel.format("B")})
    _item(conn, feed, "3", served=0, type_attrs={"metadata_relative_path": rel.format("0")})
    src_b = _source(conn, "source:news-b", content_type="news_article")
    src_a = _source(conn, "source:news-a", content_type="news_article")
    news = {"content_type": "news_article", "served": 1}
    b_late = _item(conn, src_b, "4", ingested_at=T0 + timedelta(hours=1), **news)
    b_early = _item(conn, src_b, "5", ingested_at=T0, **news)
    a_ext_z = _item(conn, src_a, "z", ingested_at=T0, **news)
    a_ext_y = _item(conn, src_a, "y", ingested_at=T0, **news)
    conn.execute(
        text("UPDATE corpus.content_items SET title = 'moved' WHERE item_id = :i"), {"i": ep_a}
    )

    with _statements(conn) as seen:
        found = intents.served_item_ids_in_corpus_order(
            conn, {"podcast_episode", "news_article"}, viewer=Viewer.ADMIN
        )
    assert len(seen) == 1
    assert found == [ep_b, ep_a, a_ext_y, a_ext_z, b_early, b_late]
    assert intents.served_item_ids_in_corpus_order(conn, {"news_article"}, viewer=Viewer.ADMIN) == [
        a_ext_y,
        a_ext_z,
        b_early,
        b_late,
    ]
    assert intents.served_item_ids_in_corpus_order(conn, set(), viewer=Viewer.ADMIN) == []
    conn.rollback()


def test_a_feed_whose_name_another_feeds_starts_with_comes_first_as_its_path_sorts(
    conn: Connection,  # noqa: F811
) -> None:
    """Fable review C3: the files plane sorts ``Path`` objects, part by part, so ``show/`` comes
    before ``show-2/``; compared as whole strings ``-`` (0x2d) sorts before ``/`` (0x2f) and the
    order flips. Each part is compared in byte order, as Python compares the parts."""
    from pathlib import PurePosixPath

    feed = _source(conn, raw_feed_id="feed-a")
    rel = "feeds/{}/run_1/metadata/x.metadata.json"
    names = ["show-2", "show", "show.b", "Show", "show 3"]
    ids = {
        n: _item(conn, feed, str(i), served=1, type_attrs={"metadata_relative_path": rel.format(n)})
        for i, n in enumerate(names)
    }
    found = intents.served_item_ids_in_corpus_order(conn, {"podcast_episode"}, viewer=Viewer.ADMIN)
    by_path = sorted(names, key=lambda n: PurePosixPath(rel.format(n)))
    assert by_path[:3] == ["Show", "show", "show 3"]
    assert found == [ids[n] for n in by_path]
    conn.rollback()


def test_an_items_type_attrs_are_read_by_id_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn, raw_feed_id="feed-a")
    media = {"media_url": "https://example.test/1.mp3", "media_type": "audio/mpeg"}
    one = _item(conn, source, "1", served=1, type_attrs=media)
    two = _item(conn, source, "2", served=0, type_attrs={"media_id": "m-2"})
    _item(conn, source, "3", served=1, type_attrs={"media_id": "m-3"})
    with _statements(conn) as seen:
        found = intents.item_type_attrs(conn, [two, one, 999_999, one])
    assert len(seen) == 1
    assert [(r["item_id"], r["slug"], r["type_attrs"]) for r in found] == [
        (one, "slug-1", media),
        (two, "slug-2", {"media_id": "m-2"}),
    ]
    with _statements(conn) as seen:
        assert intents.item_type_attrs(conn, []) == []
    assert seen == []
    conn.rollback()


def _entity(
    conn: Connection, natural_id: str, canonical: Optional[int] = None  # noqa: F811
) -> int:
    values: dict[str, Any] = {
        "natural_id": natural_id,
        "type": "person",
        "label": natural_id,
        "normalized_label": natural_id,
    }
    if canonical is not None:
        values["canonical_id"] = canonical
    entity_id: int = conn.execute(
        insert(entities).values(values).returning(entities.c.entity_id)
    ).scalar_one()
    return entity_id


def test_the_entity_id_map_is_each_joined_entity_of_the_types_asked_to_its_canonical(
    conn: Connection,  # noqa: F811
) -> None:
    bob = _entity(conn, "person:bob")
    _entity(conn, "person:bob-2", canonical=bob)
    _entity(conn, "person:ann")
    ai = conn.execute(
        insert(entities)
        .values(natural_id="topic:ai", type="topic", label="AI", normalized_label="ai")
        .returning(entities.c.entity_id)
    ).scalar_one()
    conn.execute(
        insert(entities).values(
            natural_id="topic:a-i",
            type="topic",
            label="A.I.",
            normalized_label="a i",
            canonical_id=ai,
        )
    )
    with _statements(conn) as seen:
        people = intents.entity_id_map(conn, ["person", "org"])
    assert len(seen) == 1
    assert people == {"person:bob-2": "person:bob"}
    assert intents.entity_id_map(conn, ["topic"]) == {"topic:a-i": "topic:ai"}
    with _statements(conn) as seen:
        assert intents.entity_id_map(conn, []) == {}
    assert seen == []
    conn.rollback()


def test_chunks_carry_their_item_range_text_times_and_canonical_speakers_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn, title="The Show")
    item = _item(conn, source, "1", served=1, published_at=T0)
    document = _document(conn, item)
    ann = _entity(conn, "person:ann")
    canonical = _entity(conn, "person:bob")
    member = _entity(conn, "person:bob-2", canonical=canonical)
    for seq, (body, start, end, speaker) in enumerate(
        [
            ("Hello world. ", 0, 1000, ann),
            ("Second part here. ", 1000, 2000, member),
            ("Third.", 2000, None, None),
        ]
    ):
        conn.execute(
            insert(segments).values(
                item_id=item,
                document_id=document,
                seq=seq,
                start_ms=start,
                end_ms=end,
                speaker_id=speaker,
                text=body,
            )
        )
    for natural_id, (start_seq, start_offset, end_seq, end_offset), speakers in (
        ("chunk:s__1:0", (0, 6, 0, 11), [ann]),
        ("chunk:s__1:1", (0, 6, 2, 5), [ann, member, canonical]),
        ("chunk:s__1:2", (2, 0, 2, 6), []),
    ):
        conn.execute(
            insert(search_chunks).values(
                natural_id=natural_id,
                item_id=item,
                document_id=document,
                start_seq=start_seq,
                start_offset=start_offset,
                end_seq=end_seq,
                end_offset=end_offset,
                speakers=speakers,
            )
        )
    with _statements(conn) as seen:
        found = intents.chunks_by_natural_ids(
            conn, ["chunk:s__1:0", "chunk:s__1:1", "chunk:s__1:2", "chunk:none", "chunk:s__1:0"]
        )
    assert len(seen) == 1
    by_id = {r["natural_id"]: r for r in found}
    assert set(by_id) == {"chunk:s__1:0", "chunk:s__1:1", "chunk:s__1:2"}
    one = by_id["chunk:s__1:0"]
    assert (one["text"], one["start_ms"], one["end_ms"], one["speakers"]) == (
        "world",
        0,
        1000,
        ["person:ann"],
    )
    assert one["item_natural_id"] == "item:1" and one["source_title"] == "The Show"
    assert one["published_at"] == T0 and one["served"] == 1 and one["document_id"] == document
    many = by_id["chunk:s__1:1"]
    assert many["text"] == "world. Second part here. Third"
    assert (many["start_ms"], many["end_ms"]) == (0, 2000)
    assert many["speakers"] == ["person:ann", "person:bob"]
    untimed = by_id["chunk:s__1:2"]
    assert (untimed["text"], untimed["start_ms"], untimed["end_ms"], untimed["speakers"]) == (
        "Third.",
        2000,
        None,
        [],
    )
    with _statements(conn) as seen:
        assert intents.chunks_by_natural_ids(conn, []) == []
    assert seen == []
    conn.rollback()


def _typed(
    conn: Connection, natural_id: str, type_: str, label: str, **kw: Any  # noqa: F811
) -> int:
    # The flags the importers set at insert (``entity_row``), unless a test sets them.
    try:
        written = entity_row(natural_id, label)
    except NotAnEntity:
        written = {}
    flags: dict[str, bool] = {
        name: written[name] for name in ("placeholder", "filler") if name in written
    }
    entity_id: int = conn.execute(
        insert(entities)
        .values(
            natural_id=natural_id,
            type=type_,
            label=label,
            normalized_label=label.lower(),
            **{**flags, **kw},
        )
        .returning(entities.c.entity_id)
    ).scalar_one()
    return entity_id


def _carry(
    conn: Connection, item: int, entity: int, role: str, published: Optional[datetime]  # noqa: F811
) -> None:
    conn.execute(
        insert(item_entities).values(
            item_id=item,
            entity_id=entity,
            role=role,
            published_at=published,
            content_type="podcast",
        )
    )


def test_entities_by_natural_ids_carry_their_own_labels_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    topic = _typed(conn, "topic:ai-safety", "topic", "AI Safety")
    with _statements(conn) as seen:
        found = intents.entities_by_natural_ids(conn, ["topic:ai-safety", "topic:missing"])
    assert len(seen) == 1
    assert found == [
        {
            "entity_id": topic,
            "natural_id": "topic:ai-safety",
            "type": "topic",
            "label": "AI Safety",
            "normalized_label": "ai safety",
        }
    ]
    conn.rollback()


def test_item_entities_of_are_one_row_per_role_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn)
    one, two = _item(conn, source, "1", published_at=T0), _item(conn, source, "2")
    zeta = _typed(conn, "topic:zeta", "topic", "Zeta")
    alpha = _typed(conn, "person:alpha", "person", "Alpha")
    _carry(conn, one, zeta, "mentions", T0)
    _carry(conn, one, zeta, "about", T0)
    _carry(conn, one, alpha, "mentions", T0)
    _carry(conn, two, zeta, "mentions", None)
    with _statements(conn) as seen:
        got = intents.item_entities_of(conn, [one, two, one])
    assert len(seen) == 1
    # No KG nodes here, so each item's rows go by label, then written id and role.
    assert [(r["item_id"], r["role"], r["natural_id"]) for r in got] == [
        (one, "mentions", "person:alpha"),
        (one, "about", "topic:zeta"),
        (one, "mentions", "topic:zeta"),
        (two, "mentions", "topic:zeta"),
    ]
    only = intents.item_entities_of(conn, [one], roles={"about"})
    assert [r["natural_id"] for r in only] == ["topic:zeta"]
    conn.rollback()


def test_item_entities_of_include_hosts_and_guests_under_the_ledgers_display_name(
    conn: Connection,  # noqa: F811
) -> None:
    """Operator, 2026-11-28: an item's hosts and guests come from ``person_roles``, edges or not
    (``mentioned`` is the KG's own ``MENTIONS``). Every entity shows ``shown_label`` (D2.2): its
    canonical cluster's published ``display_name``, else the canonical's own label, so an alias
    never shows its own spelling (it did where the ledger had no evidence, "Match files")."""
    source = _source(conn)
    item = _item(conn, source, "1", published_at=T0)
    shown = _typed(conn, "person:tom-holland", "person", "Tom Holland")
    written = _typed(conn, "person:tom", "person", "tom", canonical_id=shown)
    tied = _typed(conn, "person:chip-nguyen", "person", "Chip Nguyen")
    guest = _typed(conn, "person:chip-huyen", "person", "Chip Huyen", canonical_id=tied)
    aside = _typed(conn, "person:ann", "person", "Ann")
    merged = _typed(conn, "topic:rome", "topic", "Rome")
    topic = _typed(conn, "topic:roma", "topic", "Roma", canonical_id=merged)
    served, old = _build(conn, "published"), _build(conn, "retired")
    conn.execute(
        insert(identity_clusters),
        [
            _named(served, shown, "Tom Holland", {"rule": "publisher"}),
            _named(served, tied, "Chip Nguyen", {}),
            _named(old, tied, "Chip Nguyen", {"rule": "frequency"}),
            _named(served, merged, "Rome", {"rule": "frequency"}, scope="topic"),
        ],
    )
    conn.execute(
        insert(person_roles),
        [
            {"item_id": item, "person_id": written, "role": "host"},
            {"item_id": item, "person_id": guest, "role": "guest"},
            {"item_id": item, "person_id": aside, "role": "mentioned"},
        ],
    )
    _carry(conn, item, written, "contributes_to", T0)
    _carry(conn, item, topic, "mentions", T0)
    with _statements(conn) as seen:
        got = intents.item_entities_of(conn, [item])
    assert len(seen) == 1
    assert [
        (r["role"], r["natural_id"], r["type"], r["label"], r["normalized_label"]) for r in got
    ] == [
        ("guest", "person:chip-huyen", "person", "Chip Nguyen", "chip huyen"),
        ("mentions", "topic:roma", "topic", "Rome", "roma"),
        ("contributes_to", "person:tom", "person", "Tom Holland", "tom"),
        ("host", "person:tom", "person", "Tom Holland", "tom"),
    ]
    hosts = intents.item_entities_of(conn, [item], roles={"host", "guest"})
    assert [r["natural_id"] for r in hosts] == ["person:chip-huyen", "person:tom"]
    conn.rollback()


def test_item_entities_of_follow_the_kg_files_order_within_an_item(
    conn: Connection,  # noqa: F811
) -> None:
    """corpus_0019 (player, 2026-11-28): the extraction lists entities strongest first and the
    episode page shows them in that order, so an item's rows follow its ``item_nodes.position``, a
    host from ``person_roles`` among them; rows with no KG node (the bridge's ``about``) come last,
    by label."""
    source = _source(conn)
    one, two = _item(conn, source, "1", published_at=T0), _item(conn, source, "2")
    zeta = _typed(conn, "topic:zeta", "topic", "Zeta")
    alpha = _typed(conn, "topic:alpha", "topic", "Alpha")
    host = _typed(conn, "person:bo", "person", "Bo")
    aside = _typed(conn, "topic:aside", "topic", "Aside")
    _carry(conn, one, zeta, "mentions", T0)
    _carry(conn, one, alpha, "mentions", T0)
    _carry(conn, one, aside, "about", T0)
    _carry(conn, two, alpha, "mentions", None)
    conn.execute(insert(person_roles).values(item_id=one, person_id=host, role="host"))
    conn.execute(
        insert(item_nodes),
        [
            {"item_id": one, "entity_id": zeta, "position": 2},
            {"item_id": one, "entity_id": host, "position": 3},
            {"item_id": one, "entity_id": alpha, "position": 5},
            {"item_id": two, "entity_id": alpha, "position": 1},
        ],
    )
    with _statements(conn) as seen:
        got = intents.item_entities_of(conn, [two, one])
    assert len(seen) == 1
    assert [(r["item_id"], r["natural_id"], r["position"]) for r in got] == [
        (one, "topic:zeta", 2),
        (one, "person:bo", 3),
        (one, "topic:alpha", 5),
        (one, "topic:aside", None),
        (two, "topic:alpha", 1),
    ]
    conn.rollback()


def test_kg_item_nodes_are_each_served_kg_items_nodes_as_its_file_holds_them(
    conn: Connection,  # noqa: F811
) -> None:
    """Player G2: the corpus KG index's rows form. Each served item with a KG, its nodes in file
    order with their written id, KG node type and own properties; an unserved item, one with no
    KG, or one of another content type is left out. One statement.

    The props are as corpus_0027 keeps them (database, 2026-11-30): the rest is rebuilt by
    ``artifacts_from_rows.kg_node_properties``. Ann is both a byline and a guest of the item, so
    the non-author role join must not give her two nodes."""
    source = _source(conn)
    one = _item(conn, source, "1", served=1, has_kg=True)
    hidden = _item(conn, source, "2", served=0, has_kg=True)
    bare = _item(conn, source, "3", served=1, has_kg=False)
    news = _item(conn, source, "4", served=1, has_kg=True, content_type="news_article")
    # Created against file order, so entity ids sort opposite to position and only the
    # position order passes (fable review, 2026-11-30: a mutant ordering by entity id survived).
    acme = _typed(conn, "org:acme", "org", "Acme")
    ann = _typed(conn, "person:ann", "person", "Ann")
    ai = _typed(conn, "topic:ai", "topic", "AI")
    paper = _typed(conn, "org:paper", "org", "The Paper")
    assert acme < ann < ai < paper
    conn.execute(
        insert(item_nodes),
        [
            {"item_id": one, "entity_id": acme, "position": 4, "props": {"label": "Acme Inc."}},
            {"item_id": one, "entity_id": ai, "position": 1, "props": {"label": "AI"}},
            {"item_id": one, "entity_id": ann, "position": 2, "props": {"label": "Ann"}},
            {"item_id": one, "entity_id": paper, "position": 5, "props": {"name": "The Paper"}},
            {"item_id": hidden, "entity_id": ai, "position": 0, "props": {}},
            {"item_id": bare, "entity_id": ai, "position": 0, "props": {}},
            {"item_id": news, "entity_id": ai, "position": 0, "props": {}},
        ],
    )
    conn.execute(
        insert(person_roles),
        [
            {"item_id": one, "person_id": ann, "role": "author"},
            {"item_id": one, "person_id": ann, "role": "guest"},
        ],
    )
    with _statements(conn) as seen:
        got = intents.kg_item_nodes(conn, ["podcast_episode"], viewer=Viewer.ADMIN)
    assert len(seen) == 1
    # What no row holds is stored as the file had it (the item's own spelling "A.I.", "Acme
    # Inc."); the slug, a person's name and role come from the written id, the entity and
    # person_roles (corpus_0027).
    assert got == {
        one: [
            {"id": "topic:ai", "type": "Topic", "properties": {"label": "AI", "slug": "ai"}},
            {
                "id": "person:ann",
                "type": "Person",
                "properties": {"label": "Ann", "name": "Ann", "role": "guest"},
            },
            {
                "id": "org:acme",
                "type": "Organization",
                "properties": {"label": "Acme Inc.", "name": "Acme Inc.", "role": "mentioned"},
            },
            {"id": "org:paper", "type": "Organization", "properties": {"name": "The Paper"}},
        ]
    }
    assert set(intents.kg_item_nodes(conn, ["news_article"], viewer=Viewer.ADMIN)) == {news}
    assert intents.kg_item_nodes(conn, [], viewer=Viewer.ADMIN) == {}
    conn.rollback()


def _named(
    build_id: int,
    canonical_id: int,
    display_name: Optional[str],
    display_evidence: dict[str, Any],
    scope: str = "person",
) -> dict[str, Any]:
    return {
        "build_id": build_id,
        "cluster_id": canonical_id,
        "scope": scope,
        "canonical_id": canonical_id,
        "display_name": display_name,
        "display_evidence": display_evidence,
        "member_count": 2,
    }


def test_entity_items_reach_every_member_of_the_canonical_once_newest_first(
    conn: Connection,  # noqa: F811
) -> None:
    """GI and KG write one topic under two ids (CRFC-005 §3.3): asked by either, the list holds
    the items of both, each once, newest first, and pages without repeats."""
    source = _source(conn)
    kg = _typed(conn, "topic:recursive-self-improvement", "topic", "RSI")
    gi = _typed(conn, "topic:improvement-recursive-self", "topic", "RSI", canonical_id=kg)
    other = _typed(conn, "topic:other", "topic", "Other")
    items = [
        _item(conn, source, str(n), served=1, published_at=T0 + timedelta(days=n)) for n in range(4)
    ]
    undated = _item(conn, source, "u", served=1)
    hidden = _item(conn, source, "h", served=0, published_at=T0)
    _carry(conn, items[0], kg, "mentions", T0)
    _carry(conn, items[0], gi, "about", T0)
    _carry(conn, items[1], gi, "about", T0 + timedelta(days=1))
    _carry(conn, items[2], kg, "mentions", T0 + timedelta(days=2))
    _carry(conn, items[3], other, "mentions", T0 + timedelta(days=3))
    _carry(conn, undated, kg, "mentions", None)
    _carry(conn, hidden, kg, "mentions", T0)
    with _statements(conn) as seen:
        first = intents.entity_items(
            conn, "topic:improvement-recursive-self", limit=2, viewer=Viewer.ADMIN
        )
    assert len(seen) == 1
    assert [r["item_id"] for r in first] == [items[2], items[1]]
    rest = intents.entity_items(
        conn,
        "topic:recursive-self-improvement",
        after=intents.cursor_of(first[-1]),
        limit=10,
        viewer=Viewer.ADMIN,
    )
    assert [r["item_id"] for r in rest] == [items[0], undated]
    assert intents.entity_items(conn, "topic:missing", viewer=Viewer.ADMIN) == []
    assert (
        intents.entity_items(
            conn, "topic:other", content_types={"news_article"}, viewer=Viewer.ADMIN
        )
        == []
    )
    with pytest.raises(ValueError, match="between 1 and 200"):
        intents.entity_items(conn, "topic:other", limit=0, viewer=Viewer.ADMIN)
    conn.rollback()


def _insight(
    conn: Connection, item: int, doc: int, n: str, rank: int, **kw: Any  # noqa: F811
) -> int:
    values: dict[str, Any] = {
        "natural_id": f"insight:{n}",
        "item_id": item,
        "document_id": doc,
        "insight_type": "claim",
        "rank": rank,
        "routing_tag": "surface",
        "grounded": True,
        "text_origin": "authored",
        "text": f"Insight {n}",
        **kw,
    }
    insight_id: int = conn.execute(
        insert(insights).values(values).returning(insights.c.insight_id)
    ).scalar_one()
    return insight_id


def _quote(
    conn: Connection, item: int, doc: int, n: str, insight: int, ord_: int, **kw: Any  # noqa: F811
) -> int:
    evidence_id: int = conn.execute(
        insert(evidence)
        .values(
            natural_id=f"quote:{n}",
            item_id=item,
            document_id=doc,
            start_seq=0,
            start_offset=0,
            end_seq=0,
            end_offset=5,
            text=f"Quote {n}",
            **kw,
        )
        .returning(evidence.c.evidence_id)
    ).scalar_one()
    conn.execute(
        insert(insight_support).values(insight_id=insight, evidence_id=evidence_id, ord=ord_)
    )
    return evidence_id


def test_item_insights_carry_their_quotes_and_speakers_by_rank_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    """Rank order, quotes in ``ord`` order with the canonical's label as the speaker; hidden
    insights and those of a superseded document are left out."""
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    newer = _document(conn, item, version=2, supersedes_id=doc)
    canon = _typed(conn, "person:ada-lovelace", "person", "Ada Lovelace")
    alias = _typed(conn, "person:ada", "person", "Ada", canonical_id=canon)
    second = _insight(conn, item, newer, "b", 2, salience=0.4)
    first = _insight(conn, item, newer, "a", 1, salience=0.9, position_hint=0.3)
    hidden = _insight(conn, item, newer, "hidden", 0, visible=False)
    old = _insight(conn, item, doc, "old", 0)
    _quote(conn, item, newer, "q2", first, 2, start_ms=2000, end_ms=3000)
    _quote(conn, item, newer, "q1", first, 1, speaker_id=alias, start_ms=1000, end_ms=1500)
    _quote(conn, item, newer, "b1", second, 1)
    _quote(conn, item, newer, "h1", hidden, 1)
    _quote(conn, item, doc, "o1", old, 1)
    with _statements(conn) as seen:
        got = intents.item_insights(conn, [item], viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert [(r["insight_id"], r["natural_id"]) for r in got] == [
        (first, "insight:a"),
        (second, "insight:b"),
    ]
    assert [(q["natural_id"], q["speaker"], q["speaker_natural_id"]) for q in got[0]["quotes"]] == [
        ("quote:q1", "Ada Lovelace", "person:ada-lovelace"),
        ("quote:q2", None, None),
    ]
    assert got[0]["quotes"][0]["start_ms"] == 1000 and got[0]["salience"] == pytest.approx(0.9)
    assert [q["natural_id"] for q in got[1]["quotes"]] == ["quote:b1"]
    assert got[0]["position_hint"] == 0.3 and got[1]["position_hint"] is None
    assert intents.item_insights(conn, [], viewer=Viewer.ADMIN) == []
    conn.rollback()


def test_quote_speakers_and_mentions_show_the_published_decided_display_name(
    conn: Connection,  # noqa: F811
) -> None:
    """Review R5: the quotes and mentions read the published build's decided names once a
    statement, not a subquery a row, and show what :func:`intents.shown_label` shows: the
    published cluster's ``display_name`` when its display is decided, else the canonical's own
    label, never a retired build's name."""
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    decided = _typed(conn, "person:tom-holland", "person", "tom holland")
    alias = _typed(conn, "person:tom", "person", "Tom", canonical_id=decided)
    undecided = _typed(conn, "person:chip", "person", "Chip")
    retired = _typed(conn, "person:ann", "person", "Ann")
    topic = _typed(conn, "topic:rome", "topic", "rome")
    served, old = _build(conn, "published"), _build(conn, "retired")
    conn.execute(
        insert(identity_clusters),
        [
            _named(served, decided, "Tom Holland", {"rule": "publisher"}),
            _named(served, undecided, "Chip Nguyen", {}),
            _named(old, retired, "Ann Smith", {"rule": "frequency"}),
            _named(served, topic, "Rome", {"rule": "frequency"}, scope="topic"),
        ],
    )
    insight = _insight(conn, item, doc, "a", 1)
    for n, speaker in enumerate((alias, undecided, retired)):
        _quote(conn, item, doc, f"q{n}", insight, n, speaker_id=speaker)
    conn.execute(
        insert(insight_mentions),
        [
            {"insight_id": insight, "entity_id": e, "kind": kind, "item_id": item, "rank": 0}
            for e, kind in ((topic, "ABOUT"), (alias, "MENTIONS_PERSON"))
        ],
    )
    (got,) = intents.item_insights(conn, [item], viewer=Viewer.ADMIN)
    assert [q["speaker"] for q in got["quotes"]] == ["Tom Holland", "Chip", "Ann"]
    assert [(m["natural_id"], m["shown_label"]) for m in got["mentions"]] == [
        ("topic:rome", "Rome"),
        ("person:tom", "Tom Holland"),
    ]
    assert intents.shown_label(conn, [decided, undecided, retired, topic]) == {
        decided: "Tom Holland",
        undecided: "Chip",
        retired: "Ann",
        topic: "Rome",
    }
    conn.rollback()


def test_item_insights_carry_the_gi_views_remaining_fields(
    conn: Connection,  # noqa: F811
) -> None:
    """corpus_0017's fields: the insight's confidence and voice type; each quote's character span
    and source language; the insight's source language is its first translated served quote's in
    ``ord`` order (``gi_view.insights_from_gi``), and ``None`` when no quote is translated."""
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    newer = _document(conn, item, version=2, supersedes_id=doc)
    told = _insight(conn, item, newer, "a", 1, confidence=0.75, speaker_voice_type="person")
    plain = _insight(conn, item, newer, "b", 2)
    # A quote on the superseded document is not served, so its language is not the insight's.
    _quote(conn, item, doc, "old", told, 0, translated_from="es")
    _quote(conn, item, newer, "q1", told, 1, char_start=0, char_end=5)
    _quote(conn, item, newer, "q2", told, 2, translated_from="de", char_start=10, char_end=20)
    _quote(conn, item, newer, "q3", told, 3, translated_from="fr")
    _quote(conn, item, newer, "q4", plain, 1)
    with _statements(conn) as seen:
        got = {r["insight_id"]: r for r in intents.item_insights(conn, [item], viewer=Viewer.ADMIN)}
    assert len(seen) == 1
    a, b = got[told], got[plain]
    assert a["confidence"] == pytest.approx(0.75) and a["speaker_voice_type"] == "person"
    assert [
        (q["natural_id"], q["char_start"], q["char_end"], q["translated_from"]) for q in a["quotes"]
    ] == [
        ("quote:q1", 0, 5, None),
        ("quote:q2", 10, 20, "de"),
        ("quote:q3", None, None, "fr"),
    ]
    assert a["translated_from"] == "de"
    assert b["translated_from"] is None and b["confidence"] is None
    assert b["speaker_voice_type"] is None
    conn.rollback()


def test_person_items_reach_every_member_once_of_the_roles_asked(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn)
    canon = _typed(conn, "person:ada-lovelace", "person", "Ada Lovelace")
    alias = _typed(conn, "person:ada", "person", "Ada", canonical_id=canon)
    old = _item(conn, source, "old", served=1, published_at=T0)
    new = _item(conn, source, "new", served=1, published_at=T0 + timedelta(days=1))
    conn.execute(
        insert(person_roles),
        [
            {"item_id": old, "person_id": canon, "role": "host"},
            {"item_id": old, "person_id": alias, "role": "guest"},
            {"item_id": new, "person_id": alias, "role": "guest"},
        ],
    )
    with _statements(conn) as seen:
        got = intents.person_items(conn, "person:ada-lovelace", viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert [r["item_id"] for r in got] == [new, old]
    assert [
        r["item_id"]
        for r in intents.person_items(conn, "person:ada", roles={"host"}, viewer=Viewer.ADMIN)
    ] == [old]
    conn.rollback()


def test_item_insights_apply_commons_read_time_attribution_rule(
    conn: Connection,  # noqa: F811
) -> None:
    """RFC-131 S3 on the rows: a raw-labelled speaker is no speaker; an insight whose quotes name
    nobody and include a raw label is unattributed, as is one routed ``connect`` (what
    ``surfaceable`` false stored); a named
    quote beside a raw one keeps the insight attributed."""
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    raw = _typed(conn, "person:speaker-07", "person", "SPEAKER_07")
    named = _typed(conn, "person:ada", "person", "Ada")
    only_raw = _insight(conn, item, doc, "raw", 1)
    _quote(conn, item, doc, "r1", only_raw, 1, speaker_id=raw)
    mixed = _insight(conn, item, doc, "mixed", 2)
    _quote(conn, item, doc, "m1", mixed, 1, speaker_id=raw)
    _quote(conn, item, doc, "m2", mixed, 2, speaker_id=named)
    unsurfaceable = _insight(conn, item, doc, "unsurfaceable", 3, routing_tag="connect")
    _quote(conn, item, doc, "x1", unsurfaceable, 1, speaker_id=named)
    unnamed = _insight(conn, item, doc, "unnamed", 4)
    _quote(conn, item, doc, "n1", unnamed, 1)
    got = {r["natural_id"]: r for r in intents.item_insights(conn, [item], viewer=Viewer.ADMIN)}
    assert got["insight:raw"]["attributed"] is False
    assert got["insight:raw"]["quotes"][0]["speaker"] is None
    assert "written_label" not in got["insight:raw"]["quotes"][0]
    assert got["insight:mixed"]["attributed"] is True
    assert [q["speaker"] for q in got["insight:mixed"]["quotes"]] == [None, "Ada"]
    assert got["insight:unsurfaceable"]["attributed"] is False
    assert got["insight:unnamed"]["attributed"] is True
    conn.rollback()


def test_an_insight_is_shown_only_grounded_with_a_quote_and_a_quote_only_with_a_shown_insight(
    conn: Connection,  # noqa: F811
) -> None:
    """Plan row 22 (operator, 2026-12-01: "we should not display ... no quote and not grounded
    insights"): ``graph._insight_ok`` needs ``grounded`` true and a current supporting quote, and
    ``graph._quote_ok`` a shown insight the quote supports, so a hidden insight's words do not
    reach a surface through its quotes."""
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    newer = _document(conn, item, version=2, supersedes_id=doc)
    ada = _typed(conn, "person:ada", "person", "Ada")
    shown = _insight(conn, item, newer, "shown", 1, grounded=True)
    quoteless = _insight(conn, item, newer, "quoteless", 2, grounded=True)
    ungrounded = _insight(conn, item, newer, "ungrounded", 3, grounded=False)
    unknown = _insight(conn, item, newer, "unknown", 4, grounded=None)
    stale_only = _insight(conn, item, newer, "stale-only", 5, grounded=True)
    _quote(conn, item, newer, "s1", shown, 1, speaker_id=ada)
    shared = _quote(conn, item, newer, "both", ungrounded, 1, speaker_id=ada)
    conn.execute(insert(insight_support).values(insight_id=shown, evidence_id=shared, ord=2))
    _quote(conn, item, newer, "u1", ungrounded, 2, speaker_id=ada)
    _quote(conn, item, newer, "n1", unknown, 1, speaker_id=ada)
    _quote(conn, item, doc, "old", stale_only, 1, speaker_id=ada)
    got = intents.item_insights(conn, [item], viewer=Viewer.ADMIN)
    assert [r["natural_id"] for r in got] == ["insight:shown"]
    assert [q["natural_id"] for q in got[0]["quotes"]] == ["quote:s1", "quote:both"]
    assert quoteless not in {r["insight_id"] for r in got}
    brief = intents.person_brief(conn, "person:ada", viewer=Viewer.ADMIN)
    assert [r["natural_id"] for r in brief["insights"]] == ["insight:shown"]
    assert [q["natural_id"] for q in brief["quotes"]] == ["quote:s1", "quote:both"]
    asked = ["quote:s1", "quote:both", "quote:u1", "quote:n1", "quote:old", "quote:missing"]
    with _statements(conn) as seen:
        hits = intents.quotes_by_natural_ids(conn, asked, viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert [(q["natural_id"], q["item_natural_id"], q["speaker"]) for q in hits] == [
        ("quote:both", "item:1", "Ada"),
        ("quote:s1", "item:1", "Ada"),
    ]
    assert intents.quotes_by_natural_ids(conn, [], viewer=Viewer.ADMIN) == []
    conn.rollback()


def _gi_insights(gi: dict[str, Any]) -> list[tuple[str, Optional[bool], int]]:
    """Each Insight node's text, ``grounded`` and number of ``SUPPORTED_BY`` quotes, in order."""
    quotes: dict[str, int] = {}
    for edge in gi["edges"]:
        if edge["type"] == "SUPPORTED_BY":
            quotes[edge["from"]] = quotes.get(edge["from"], 0) + 1
    return [
        (n["properties"]["text"], n["properties"]["grounded"], quotes.get(n["id"], 0))
        for n in gi["nodes"]
        if n["type"] == "Insight"
    ]


def test_the_enrichers_gi_from_rows_carries_every_current_insight_grounded_or_not(
    conn: Connection,  # noqa: F811
) -> None:
    """Plan row 31 (Common's files-vs-rows nightly test, v3's ep-034d8bc4204034df: 3 insights, 2
    grounded): the enrichers read every current insight with its current quotes, grounded or not
    and with a quote or not, as they read the GI file (``rows_inputs.gi_doc``); a serving read
    (``gi_from_rows``) keeps the shown ones (row 22). A quote cut from a superseded document is in
    neither."""
    from podcast_scraper.db.artifacts_from_rows import gi_from_rows
    from podcast_scraper.enrichment import rows_inputs

    source = _source(conn)
    item = _item(conn, source, "1", served=1, has_gi=True)
    doc = _document(conn, item)
    newer = _document(conn, item, version=2, supersedes_id=doc)
    grounded = _insight(conn, item, newer, "grounded", 1, grounded=True)
    ungrounded = _insight(conn, item, newer, "ungrounded", 2, grounded=False)
    _insight(conn, item, newer, "quoteless", 3, grounded=True)
    _quote(conn, item, newer, "g1", grounded, 1)
    _quote(conn, item, newer, "u1", ungrounded, 1)
    _quote(conn, item, doc, "old", ungrounded, 2)
    assert _gi_insights(rows_inputs.gi_doc(item, conn)) == [
        ("Insight grounded", True, 1),
        ("Insight ungrounded", False, 1),
        ("Insight quoteless", True, 0),
    ]
    assert _gi_insights(gi_from_rows(conn, item, viewer=Viewer.ADMIN) or {}) == [
        ("Insight grounded", True, 1)
    ]
    conn.rollback()


def _segment(c: Connection, item: int, document: int, seq: int, **fields: Any) -> None:
    c.execute(
        insert(segments).values(
            {"item_id": item, "document_id": document, "seq": seq, "text": f"s{seq}", **fields}
        )
    )


def test_item_segments_read_the_served_document_of_one_variant_in_one_statement(
    conn: Connection,  # noqa: F811
) -> None:
    source = _source(conn)
    one, two = _item(conn, source, "1"), _item(conn, source, "2")
    old = _document(conn, one, variant="raw")
    new = _document(conn, one, variant="raw", version=2, supersedes_id=old)
    english = _document(conn, one, variant="en")
    _segment(conn, one, old, 0, text="stale")
    _segment(conn, one, new, 1, text="b", start_ms=10, end_ms=20, voice_type="commercial")
    _segment(
        conn,
        one,
        new,
        0,
        text="a",
        speaker_label="SPEAKER_00",
        voice_type="person",
        speaker_role="host",
        source_segment_id="seg-0",
    )
    _segment(conn, one, english, 0, text="english")
    with _statements(conn) as seen:
        rows = intents.item_segments(conn, [one, two], "raw")
    assert len(seen) == 1
    assert [(r["seq"], r["text"]) for r in rows] == [(0, "a"), (1, "b")]
    assert rows[0]["speaker_label"] == "SPEAKER_00" and rows[0]["speaker_role"] == "host"
    assert rows[0]["source_segment_id"] == "seg-0" and rows[1]["voice_type"] == "commercial"
    assert rows[0]["speaker"] is None
    assert set(rows[0]) == set(intents.SEGMENT_COLUMNS)
    assert [r["text"] for r in intents.item_segments(conn, [one], "en")] == ["english"]
    assert intents.item_segments(conn, [two], "raw") == []
    with pytest.raises(ValueError, match="variant"):
        intents.item_segments(conn, [one], "fr")
    conn.rollback()


def test_item_segments_with_ms_windows_are_the_segments_overlapping_a_window(
    conn: Connection,  # noqa: F811
) -> None:
    """``ms_windows``: per item, only the segments with ``end_ms > lo and start_ms < hi`` for one
    of its windows, in the same order and columns, in the same one statement; an item the
    mapping does not name, or names with no window, has no rows; an untimed segment overlaps
    nothing."""
    source = _source(conn)
    one, two, three = (_item(conn, source, n) for n in ("1", "2", "3"))
    for item in (one, two, three):
        doc = _document(conn, item, variant="raw")
        for seq, (start, end) in enumerate([(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000)]):
            _segment(conn, item, doc, seq, start_ms=start, end_ms=end)
        _segment(conn, item, doc, 4)
    whole = intents.item_segments(conn, [one, two, three], "raw")
    windows = {one: [(1000, 2000)], two: [(500, 1500), (3999, 9000)], three: []}
    with _statements(conn) as seen:
        rows = intents.item_segments(conn, [one, two, three], "raw", ms_windows=windows)
    assert len(seen) == 1
    assert rows == [
        r
        for r in whole
        if r["start_ms"] is not None
        and any(r["end_ms"] > lo and r["start_ms"] < hi for lo, hi in windows.get(r["item_id"], ()))
    ]
    assert [(r["item_id"], r["seq"]) for r in rows] == [(one, 1), (two, 0), (two, 1), (two, 3)]
    assert intents.item_segments(conn, [one, two], "raw", ms_windows={three: [(0, 9000)]}) == []
    assert intents.item_segments(conn, [one], "raw", ms_windows={}) == []
    # The variant chosen per item reads the same windows.
    assert intents.item_segments(conn, [one, two, three], ms_windows=windows) == rows
    conn.rollback()


def test_item_sidecars_are_read_by_item_and_kind_and_the_revision_is_the_cache_token(
    conn: Connection,  # noqa: F811
) -> None:
    from podcast_scraper.db.schema import item_sidecars

    source = _source(conn)
    one = _item(conn, source, "1")
    conn.execute(
        insert(item_sidecars).values(
            [
                {"item_id": one, "kind": "translation", "body": {"status": "done"}},
                {"item_id": one, "kind": "audioref", "body": {"long": []}},
            ]
        )
    )
    with _statements(conn) as seen:
        rows = intents.item_sidecars_of(conn, [one], ["translation", "asr"])
    assert len(seen) == 1
    assert [(r["kind"], r["body"]) for r in rows] == [("translation", {"status": "done"})]
    assert intents.item_sidecars_of(conn, [one], []) == []
    before = intents.revision(conn)
    conn.execute(text("UPDATE corpus.corpus_revision SET revision = revision + 1"))
    assert intents.revision(conn) == before + 1
    conn.rollback()


def test_a_feeds_speaker_diagnostics_are_its_served_items_bodies_by_raw_feed_id(
    conn: Connection,  # noqa: F811
) -> None:
    from podcast_scraper.db.schema import item_sidecars

    feed = _source(conn, raw_feed_id="sha256:feed")
    other = _source(conn, "source:b", raw_feed_id="sha256:other")
    two, one = _item(conn, feed, "2"), _item(conn, feed, "1")
    gone, bare = _item(conn, feed, "3", served=0), _item(conn, feed, "4")
    elsewhere = _item(conn, other, "5")
    conn.execute(
        insert(item_sidecars).values(
            [
                {"item_id": i, "kind": "speaker_diagnostics", "body": {"voices": [n]}}
                for i, n in ((one, "1"), (two, "2"), (gone, "3"), (elsewhere, "5"))
            ]
            + [{"item_id": bare, "kind": "asr", "body": {}}]
        )
    )
    with _statements(conn) as seen:
        rows = intents.feed_speaker_diagnostics(conn, "sha256:feed", viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert rows == [
        {"natural_id": "item:1", "body": {"voices": ["1"]}},
        {"natural_id": "item:2", "body": {"voices": ["2"]}},
    ]
    assert intents.feed_speaker_diagnostics(conn, "sha256:none", viewer=Viewer.ADMIN) == []
    conn.rollback()


def test_a_feeds_speaker_diagnostics_stamp_moves_with_each_served_sidecar_and_reads_no_body(
    conn: Connection,  # noqa: F811
) -> None:
    """What Common's feed cache keys on (database's review R11): it changes when a served item's
    sidecar is rewritten (an older ``updated_at`` too: a sync that started first and committed
    last), added or removed; not for another feed's or another
    kind's rows, nor an unserved item's. One statement."""
    from podcast_scraper.db.schema import item_sidecars

    feed = _source(conn, raw_feed_id="sha256:feed")
    other = _source(conn, "source:b", raw_feed_id="sha256:other")
    one, two = _item(conn, feed, "1"), _item(conn, feed, "2")
    elsewhere, gone = _item(conn, other, "5"), _item(conn, feed, "4", served=0)

    def at(day: int) -> datetime:
        return datetime(2026, 12, day, tzinfo=timezone.utc)

    conn.execute(
        insert(item_sidecars).values(
            [
                {"item_id": i, "kind": "speaker_diagnostics", "body": {}, "updated_at": at(d)}
                for i, d in ((one, 1), (two, 3), (elsewhere, 1), (gone, 1))
            ]
            + [{"item_id": one, "kind": "asr", "body": {}, "updated_at": at(1)}]
        )
    )

    def stamp() -> str:
        with _statements(conn) as seen:
            found = intents.feed_speaker_diagnostics_stamp(conn, "sha256:feed", viewer=Viewer.ADMIN)
        assert len(seen) == 1 and "body" not in seen[0]
        return found

    def touch(item: int, kind: str, day: int) -> None:
        conn.execute(
            item_sidecars.update()
            .where(item_sidecars.c.item_id == item, item_sidecars.c.kind == kind)
            .values(updated_at=at(day))
        )

    first = stamp()
    touch(elsewhere, "speaker_diagnostics", 9)
    touch(one, "asr", 9)
    touch(gone, "speaker_diagnostics", 9)
    assert stamp() == first
    touch(one, "speaker_diagnostics", 2)
    rewritten = stamp()
    assert rewritten != first
    three = _item(conn, feed, "3")
    conn.execute(insert(item_sidecars).values(item_id=three, kind="speaker_diagnostics", body={}))
    added = stamp()
    assert added not in (first, rewritten)
    conn.execute(item_sidecars.delete().where(item_sidecars.c.item_id == three))
    assert stamp() == rewritten
    assert intents.feed_speaker_diagnostics_stamp(conn, "sha256:none", viewer=Viewer.ADMIN) == ""
    conn.rollback()


def test_a_feeds_served_episode_ids_are_its_served_items_natural_ids(
    conn: Connection,  # noqa: F811
) -> None:
    """What a reprocess on rows checks the records on disk against (database's review R11 (b)):
    the feed's served items only, sorted, in one statement."""
    feed = _source(conn, raw_feed_id="sha256:feed")
    other = _source(conn, "source:b", raw_feed_id="sha256:other")
    _item(conn, feed, "2"), _item(conn, feed, "1"), _item(conn, feed, "3", served=0)
    _item(conn, other, "5")
    with _statements(conn) as seen:
        ids = intents.feed_served_episode_ids(conn, "sha256:feed", viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert ids == ["item:1", "item:2"]
    assert intents.feed_served_episode_ids(conn, "sha256:none", viewer=Viewer.ADMIN) == []
    conn.rollback()


def _enrichment_build(c: Connection, enricher: str, state: str = "published") -> int:
    from podcast_scraper.db.schema import enrichment_builds

    build: int = c.execute(
        insert(enrichment_builds)
        .values(enricher_id=enricher, enricher_version="v1", state=state)
        .returning(enrichment_builds.c.build_id)
    ).scalar_one()
    return build


def test_enrichment_intents_read_the_published_builds_outputs_in_one_statement_each(
    conn: Connection,  # noqa: F811
) -> None:
    from podcast_scraper.db.schema import enrichment_outputs, entity_pairs

    source = _source(conn)
    item = _item(conn, source, "1")
    a, b, c = _entity(conn, "a"), _entity(conn, "b"), _entity(conn, "c")
    live = _enrichment_build(conn, "guest_coappearance")
    old = _enrichment_build(conn, "guest_coappearance", state="retired")
    density = _enrichment_build(conn, "insight_density")
    web = _enrichment_build(conn, "person_web")

    def output(build: int, enricher: str, scope: str, data: dict, **key: Any) -> None:
        conn.execute(
            insert(enrichment_outputs).values(
                build_id=build, enricher_id=enricher, scope=scope, output=data, **key
            )
        )

    output(live, "guest_coappearance", "corpus", {"n": 2})
    output(old, "guest_coappearance", "corpus", {"n": 1})
    output(density, "insight_density", "episode", {"d": 0.5}, item_id=item)
    output(web, "person_web", "entity", {"bio": "x"}, entity_id=a)
    # (b, c) is stored with a < b but written c first ("swapped"), and listed before (a, b).
    for build, x, y, score, position, detail in (
        (live, a, b, 2.0, 1, {}),
        (live, b, c, 1.0, 0, {"swapped": True, "shared": 3}),
        (old, a, c, 9.0, 0, {}),
    ):
        conn.execute(
            insert(entity_pairs).values(
                position=position,
                build_id=build,
                enricher_id="guest_coappearance",
                a=x,
                b=y,
                score=score,
                detail=detail,
            )
        )
    with _statements(conn) as seen:
        corpus = intents.corpus_enrichments(conn)
        one = intents.item_enrichments(conn, [item], ["insight_density", "topic_x"])
        person = intents.entity_enrichments(conn, "person_web", ["a", "b"])
        pairs = intents.entity_pairs_of(conn, "guest_coappearance", ["a"])
    assert len(seen) == 4
    assert [(r["enricher_id"], r["output"]) for r in corpus] == [("guest_coappearance", {"n": 2})]
    assert [(r["item_id"], r["output"]) for r in one] == [(item, {"d": 0.5})]
    assert [(r["natural_id"], r["output"]) for r in person] == [("a", {"bio": "x"})]
    assert [(r["a"], r["b"], r["score"]) for r in pairs] == [("a", "b", 2.0)]
    # Every pair of the published build, in the enricher's order and its written orientation;
    # "swapped" is the storage's and never leaves db/ (review of #2718, item 7).
    every = intents.entity_pairs_of(conn, "guest_coappearance")
    assert [(r["a"], r["b"], r["score"], r["detail"]) for r in every] == [
        ("c", "b", 1.0, {"shared": 3}),
        ("a", "b", 2.0, {}),
    ]
    assert intents.corpus_enrichments(conn, []) == []
    assert [r["enricher_id"] for r in intents.corpus_enrichments(conn, ["insight_density"])] == []
    conn.rollback()


def test_entity_enrichments_and_pairs_are_read_by_the_canonical_group(
    conn: Connection,  # noqa: F811
) -> None:
    """Plan row 22, seam review H3: an enricher wrote some outputs and pairs under an alias's
    written id (person_web 73, org_web 23, temporal_velocity 1,255 and 314 + 6,389 pairs on the
    snapshot). A read by any id of the group finds them; pairs are the canonicals', once each."""
    from podcast_scraper.db.schema import enrichment_outputs, entity_pairs

    a = _entity(conn, "a")
    a2 = _entity(conn, "a2", canonical=a)
    b, c = _entity(conn, "b"), _entity(conn, "c")
    c2 = _entity(conn, "c2", canonical=c)
    web = _enrichment_build(conn, "person_web")
    pairs = _enrichment_build(conn, "guest_coappearance")
    for entity, data in ((a2, {"bio": "under the alias"}), (c, {"bio": "c"}), (c2, {"bio": "c2"})):
        conn.execute(
            insert(enrichment_outputs).values(
                build_id=web,
                enricher_id="person_web",
                scope="entity",
                output=data,
                entity_id=entity,
            )
        )
    for x, y, score, position in (
        (a, b, 2.0, 1),
        (a2, b, 5.0, 0),
        (a, a2, 9.0, 2),
        (b, c2, 1.0, 3),
    ):
        conn.execute(
            insert(entity_pairs).values(
                position=position,
                build_id=pairs,
                enricher_id="guest_coappearance",
                a=min(x, y),
                b=max(x, y),
                score=score,
                detail={} if x < y else {"swapped": True},
            )
        )
    got = intents.entity_enrichments(conn, "person_web", ["a", "a2", "c", "c2", "b"])
    # Keyed by the id asked: its own output first, then its canonical's, then a member's.
    assert [(r["natural_id"], r["output"]["bio"]) for r in got] == [
        ("a", "under the alias"),
        ("a2", "under the alias"),
        ("c", "c"),
        ("c2", "c2"),
    ]
    every = intents.entity_enrichments(conn, "person_web", None)
    assert [(r["natural_id"], r["output"]["bio"]) for r in every] == [
        ("a", "under the alias"),
        ("c", "c"),
    ]
    # One pair per two canonicals, the first in the enricher's order; a group with itself is none.
    assert [
        (r["a"], r["b"], r["score"]) for r in intents.entity_pairs_of(conn, "guest_coappearance")
    ] == [
        ("a", "b", 5.0),
        ("b", "c", 1.0),
    ]
    by_alias = intents.entity_pairs_of(conn, "guest_coappearance", ["c2"])
    assert [(r["a"], r["b"]) for r in by_alias] == [("b", "c")]
    conn.rollback()


def test_cluster_build_meta_is_the_published_builds_fields_for_the_kinds_file(
    conn: Connection,  # noqa: F811
) -> None:
    """A theme reads the topic-clusters file's stats and inputs; a storyline and a super-theme the
    storyline file's, with its registry; a retired build is not read; none published is None."""
    from podcast_scraper.db.schema import cluster_builds

    themes, story = "search/topic_clusters.json", "enrichments/topic_theme_clusters.json"
    stats = {
        themes: {"model": "m", "threshold": 0.7, "singletons": 3, "fingerprint": "f"},
        story: {"topic_count": 9, "cluster_count": 2},
    }
    assert intents.cluster_build_meta(conn, "theme") is None
    # One insert each: a multi-row insert takes its columns from the first row.
    conn.execute(
        insert(cluster_builds).values(
            rule_version="files", state="retired", stats={themes: {"model": "old"}}
        )
    )
    conn.execute(
        insert(cluster_builds).values(
            rule_version="files",
            state="published",
            inputs={themes: {"sha256": "a"}, story: {"sha256": "b"}},
            registry_state={"storylines": {"s1": {}}},
            stats=stats,
        )
    )
    theme = intents.cluster_build_meta(conn, "theme")
    assert theme is not None
    assert (theme["stats"], theme["inputs"], theme["registry_state"]) == (
        stats[themes],
        {"sha256": "a"},
        {},
    )
    for kind in ("storyline", "super_theme"):
        got = intents.cluster_build_meta(conn, kind)
        assert got is not None
        assert (got["stats"], got["registry_state"]) == (
            stats[story],
            {"storylines": {"s1": {}}},
        )
    assert intents.cluster_build_meta(conn, "insight") is None
    with pytest.raises(ValueError):
        intents.cluster_build_meta(conn, "topic")
    conn.rollback()


def test_undecided_canonicals_are_the_published_clusters_without_display_evidence(
    conn: Connection,  # noqa: F811
) -> None:
    decided = _typed(conn, "person:tom-holland", "person", "Tom Holland")
    undecided = _typed(conn, "person:chip-nguyen", "person", "Chip Nguyen")
    retired_only = _typed(conn, "person:ann", "person", "Ann")
    topic = _typed(conn, "topic:rome", "topic", "Rome")
    assert intents.undecided_canonicals(conn) == set()
    served, old = _build(conn, "published"), _build(conn, "retired")
    conn.execute(
        insert(identity_clusters),
        [
            _named(served, decided, "Tom Holland", {"rule": "publisher"}),
            _named(served, undecided, "Chip Nguyen", {}),
            _named(served, topic, "Rome", {}, scope="topic"),
            _named(old, retired_only, "Ann", {}),
        ],
    )
    with _statements(conn) as seen:
        got = intents.undecided_canonicals(conn)
    assert len(seen) == 1
    assert got == {"person:chip-nguyen", "topic:rome"}
    conn.rollback()


def test_a_transcript_chunk_lifts_to_the_shown_insight_whose_quote_overlaps_it_most(
    conn: Connection,  # noqa: F811
) -> None:
    """Plan row 22 search M2: the lift never fired on /api/search, whose hits carry no char
    offsets. ``transcript_lifts`` matches a chunk's range to its document's quote ranges: the
    quote overlapping it by the most characters among the shown insights' quotes, in
    ``transcript_chunk_lift``'s ``lifted`` shape; a raw-label voice gives no speaker. One
    statement."""
    source = _source(conn)
    item = _item(conn, source, "1", served=1)
    doc = _document(conn, item)
    for seq, body in enumerate(["Hello world. ", "Second part here. ", "Third."]):
        conn.execute(insert(segments).values(item_id=item, document_id=doc, seq=seq, text=body))
    for natural_id, (s0, o0, s1, o1) in (
        ("chunk:a", (0, 6, 0, 11)),
        ("chunk:b", (0, 6, 2, 5)),
        ("chunk:c", (2, 0, 2, 6)),
        ("chunk:d", (1, 0, 1, 6)),
    ):
        conn.execute(
            insert(search_chunks).values(
                natural_id=natural_id,
                item_id=item,
                document_id=doc,
                start_seq=s0,
                start_offset=o0,
                end_seq=s1,
                end_offset=o1,
            )
        )
    ada = _typed(conn, "person:ada", "person", "Ada")
    raw = _typed(conn, "person:speaker-07", "person", "SPEAKER_07")
    ai = _typed(conn, "topic:ai", "topic", "AI")
    a = _insight(conn, item, doc, "a", 1)
    b = _insight(conn, item, doc, "b", 2)
    hidden = _insight(conn, item, doc, "h", 3, grounded=False)
    conn.execute(
        insert(insight_mentions).values(
            insight_id=a, entity_id=ai, kind="ABOUT", item_id=item, rank=0
        )
    )
    for n, insight, (s0, o0, s1, o1), speaker in (
        ("qa", a, (0, 0, 0, 12), ada),
        ("qb", b, (1, 0, 2, 3), raw),
        ("qh", hidden, (2, 0, 2, 6), ada),
    ):
        quote = conn.execute(
            insert(evidence)
            .values(
                natural_id=f"quote:{n}",
                item_id=item,
                document_id=doc,
                start_seq=s0,
                start_offset=o0,
                end_seq=s1,
                end_offset=o1,
                start_ms=1000,
                end_ms=2000,
                text=f"Quote {n}",
                speaker_id=speaker,
            )
            .returning(evidence.c.evidence_id)
        ).scalar_one()
        conn.execute(insert(insight_support).values(insight_id=insight, evidence_id=quote, ord=0))
    with _statements(conn) as seen:
        lifts = intents.transcript_lifts(
            conn, ["chunk:a", "chunk:b", "chunk:c", "chunk:d", "chunk:none"], viewer=Viewer.ADMIN
        )
    assert len(seen) == 1
    assert lifts["chunk:a"] == {
        "insight": {
            "id": "insight:a",
            "text": "Insight a",
            "grounded": True,
            "insight_type": "claim",
            "position_hint": None,
            "date_unverified": False,
        },
        "quote": {"timestamp_start_ms": 1000, "timestamp_end_ms": 2000},
        "speaker": {"id": "person:ada", "display_name": "Ada"},
        "topic": {"id": "topic:ai", "display_name": "AI"},
    }
    # 21 characters of quote b against 6 of quote a; the hidden insight's longer overlap loses.
    assert {k: v["insight"]["id"] for k, v in lifts.items()} == {
        "chunk:a": "insight:a",
        "chunk:b": "insight:b",
        "chunk:c": "insight:b",
        "chunk:d": "insight:b",
    }
    assert "speaker" not in lifts["chunk:b"] and "topic" not in lifts["chunk:b"]
    assert intents.transcript_lifts(conn, [], viewer=Viewer.ADMIN) == {}
    conn.rollback()


def test_the_index_source_state_is_the_newest_served_podcast_write_and_the_run_summary(
    conn: Connection,  # noqa: F811
) -> None:
    """Plan row 22 search M5: index staleness read the metadata files' mtimes, their presence
    and ``corpus_run_summary.json``; ``index_source_state`` reads the rows that stand for them,
    in one statement."""
    from podcast_scraper.db.schema import corpus_meta

    empty = intents.index_source_state(conn, viewer=Viewer.ADMIN)
    assert (empty["newest"], empty["has_items"], empty["batch_ok"]) == (None, False, None)
    source = _source(conn)
    _item(conn, source, "1", served=1, updated_at=T0)
    _item(conn, source, "2", served=1, updated_at=T0 - timedelta(days=1))
    _item(conn, source, "3", served=0, unusable=True, updated_at=T0 + timedelta(days=1))
    _item(
        conn,
        source,
        "4",
        served=1,
        content_type="news_article",
        updated_at=T0 + timedelta(days=2),
    )
    conn.execute(insert(corpus_meta).values(key="corpus_run_summary", value={"overall_ok": False}))
    with _statements(conn) as seen:
        state = intents.index_source_state(conn, viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert (state["newest"], state["has_items"], state["batch_ok"]) == (T0, True, False)
    conn.rollback()
