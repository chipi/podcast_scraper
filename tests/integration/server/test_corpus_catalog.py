"""Unit tests for Corpus Library catalog scan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper.server.corpus_catalog import (
    aggregate_feeds,
    build_catalog_rows,
    catalog_row_for_metadata_path,
    CatalogEpisodeRow,
    decode_catalog_cursor,
    encode_catalog_cursor,
    episode_list_summary_preview,
    episode_list_topics,
    feed_display_title_by_feed_id,
    filter_rows,
    index_rows_by_feed_episode,
    resolve_feed_display_title,
    slice_page,
)

# Moved from tests/unit/ — RFC-081 (not in this repository) PR-A1: tests that import [ml]/[llm] or viewer HTTP
# gated modules belong in the integration tier per UNIT_TESTING_GUIDE.md.
pytestmark = [pytest.mark.integration]


def _write_meta(
    meta: Path,
    *,
    feed_id: str | None = "feed_a",
    feed_title: str = "Show A",
    episode_id: str = "ep1",
    episode_title: str = "Episode One",
    published: str = "2024-06-15T12:00:00",
    bullets: list[str] | None = None,
    category: str | None = None,
    authors: list[str] | None = None,
    language: str | None = None,
    last_updated: str | None = None,
) -> None:
    meta.parent.mkdir(parents=True, exist_ok=True)
    feed_block: dict = {"feed_id": feed_id, "title": feed_title}
    if category is not None:
        feed_block["category"] = category
    if authors is not None:
        feed_block["authors"] = authors
    if language is not None:
        feed_block["language"] = language
    if last_updated is not None:
        feed_block["last_updated"] = last_updated
    doc: dict = {
        "feed": feed_block,
        "episode": {
            "episode_id": episode_id,
            "title": episode_title,
            "published_date": published,
        },
    }
    if bullets:
        doc["summary"] = {"title": "S", "bullets": bullets}
    meta.write_text(json.dumps(doc), encoding="utf-8")


def test_summary_text_is_the_prose_else_the_bullets_never_raw_or_short(tmp_path: Path) -> None:
    """The operator's decision of 2026-12-23 (summary_prose D5)."""
    root = tmp_path
    mdir = root / "metadata"
    mdir.mkdir(parents=True, exist_ok=True)
    doc = {
        "feed": {"feed_id": "f", "title": "S"},
        "episode": {"episode_id": "e", "title": "T", "published_date": "2024-01-01"},
        "summary": {
            "title": "Head",
            "bullets": ["b", "c", "d"],
            "short_summary": "  short body  ",
        },
    }
    (mdir / "x.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    rows = build_catalog_rows(root)
    assert len(rows) == 1
    assert rows[0].summary_text == "b c"
    doc2 = {
        "feed": {"feed_id": "f", "title": "S"},
        "episode": {"episode_id": "e2", "title": "T2", "published_date": "2024-02-01"},
        "summary": {
            "title": "H",
            "bullets": [],
            "raw_text": "  raw  ",
            "short_summary": "ignored",
        },
    }
    (mdir / "y.metadata.json").write_text(json.dumps(doc2), encoding="utf-8")
    rows2 = build_catalog_rows(root)
    by_path = {r.metadata_relative_path: r for r in rows2}
    assert by_path["metadata/y.metadata.json"].summary_text is None
    doc3 = {
        "feed": {"feed_id": "f", "title": "S"},
        "episode": {"episode_id": "e3", "title": "T3", "published_date": "2024-03-01"},
        "summary": {"bullets": ["b", "c"], "raw_text": "raw", "summary": "  The prose.  "},
    }
    (mdir / "z.metadata.json").write_text(json.dumps(doc3), encoding="utf-8")
    by_path = {r.metadata_relative_path: r for r in build_catalog_rows(root)}
    assert by_path["metadata/z.metadata.json"].summary_text == "The prose."


def test_build_catalog_rows_sorts_newest_first(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    _write_meta(
        mdir / "old.metadata.json",
        episode_id="o",
        episode_title="Old",
        published="2020-01-01T00:00:00",
    )
    _write_meta(
        mdir / "new.metadata.json",
        episode_id="n",
        episode_title="New",
        published="2024-12-01T00:00:00",
    )
    rows = build_catalog_rows(root)
    assert [r.episode_title for r in rows] == ["New", "Old"]


def test_aggregate_feeds_counts(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    _write_meta(mdir / "a.metadata.json", feed_id="f1", episode_id="1")
    _write_meta(mdir / "b.metadata.json", feed_id="f1", episode_id="2")
    _write_meta(mdir / "c.metadata.json", feed_id="f2", episode_id="3")
    rows = build_catalog_rows(root)
    agg = aggregate_feeds(rows)
    by = {x["feed_id"]: x["episode_count"] for x in agg}
    assert by["f1"] == 2 and by["f2"] == 1


def test_aggregate_feeds_surfaces_category(tmp_path: Path) -> None:
    # BS.1: the feed block's category flows through the catalog row into the aggregated feed.
    mdir = tmp_path / "metadata"
    _write_meta(mdir / "a.metadata.json", feed_id="f1", episode_id="1", category="Business")
    _write_meta(mdir / "b.metadata.json", feed_id="f2", episode_id="2")  # no category
    agg = {x["feed_id"]: x for x in aggregate_feeds(build_catalog_rows(tmp_path))}
    assert agg["f1"]["category"] == "Business"
    assert agg["f2"]["category"] is None


def test_aggregate_feeds_surfaces_authors_language_updated(tmp_path: Path) -> None:
    # #2043: already-parsed feed fields flow through the catalog row into the aggregated feed.
    mdir = tmp_path / "metadata"
    _write_meta(
        mdir / "a.metadata.json",
        feed_id="f1",
        episode_id="1",
        authors=["Jane Host", "Jane Host", "Bo Guest"],  # de-dup on the way through
        language="en",
        last_updated="2026-07-16T09:00:00",
    )
    _write_meta(mdir / "b.metadata.json", feed_id="f2", episode_id="2")  # feed carried none
    agg = {x["feed_id"]: x for x in aggregate_feeds(build_catalog_rows(tmp_path))}
    assert agg["f1"]["authors"] == ("Jane Host", "Bo Guest")
    assert agg["f1"]["language"] == "en"
    assert agg["f1"]["last_updated"] == "2026-07-16T09:00:00"
    assert agg["f2"]["authors"] == () and agg["f2"]["language"] is None
    assert agg["f2"]["last_updated"] is None


def test_build_catalog_rows_latest_feed_run_only(tmp_path: Path) -> None:
    """Two ``run_*`` trees under the same feed dir: catalog sees the lexicographically last run."""
    root = tmp_path
    doc = {
        "feed": {"feed_id": "feed_a", "title": "Show"},
        "episode": {
            "episode_id": "ep_dup",
            "title": "Same episode",
            "published_date": "2024-06-01T00:00:00",
        },
        "summary": {"title": "S", "bullets": ["a"]},
    }
    text = json.dumps(doc)
    old = (
        root
        / "feeds"
        / "rss_pod"
        / "run_20260416-120000_x"
        / "metadata"
        / "0001 - Same_20260416-120000_x.metadata.json"
    )
    new = (
        root
        / "feeds"
        / "rss_pod"
        / "run_20260417-120000_y"
        / "metadata"
        / "0001 - Same_20260417-120000_y.metadata.json"
    )
    old.parent.mkdir(parents=True, exist_ok=True)
    new.parent.mkdir(parents=True, exist_ok=True)
    old.write_text(text, encoding="utf-8")
    new.write_text(text, encoding="utf-8")

    rows = build_catalog_rows(root)
    assert len(rows) == 1
    assert "run_20260417-120000_y" in rows[0].metadata_relative_path


def test_build_catalog_rows_visual_metadata(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    mdir.mkdir(parents=True, exist_ok=True)
    doc = {
        "feed": {
            "feed_id": "f1",
            "title": "Show",
            "image_url": "https://cdn.example/feed.jpg",
        },
        "episode": {
            "episode_id": "e1",
            "title": "Ep",
            "published_date": "2024-01-01",
            "image_url": "https://cdn.example/ep.jpg",
            "duration_seconds": 125,
            "episode_number": 7,
        },
    }
    (mdir / "x.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    rows = build_catalog_rows(root)
    assert len(rows) == 1
    r = rows[0]
    assert r.feed_image_url == "https://cdn.example/feed.jpg"
    assert r.episode_image_url == "https://cdn.example/ep.jpg"
    assert r.duration_seconds == 125
    assert r.episode_number == 7


def test_aggregate_feeds_image_url_first_non_empty(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "a.metadata.json").write_text(
        json.dumps(
            {
                "feed": {"feed_id": "f", "title": "S"},
                "episode": {"episode_id": "1", "title": "A", "published_date": "2024-01-01"},
            },
        ),
        encoding="utf-8",
    )
    (mdir / "b.metadata.json").write_text(
        json.dumps(
            {
                "feed": {
                    "feed_id": "f",
                    "title": "S",
                    "image_url": "https://cdn.example/cover.png",
                },
                "episode": {"episode_id": "2", "title": "B", "published_date": "2024-02-01"},
            },
        ),
        encoding="utf-8",
    )
    rows = build_catalog_rows(root)
    agg = aggregate_feeds(rows)
    assert len(agg) == 1
    assert agg[0]["image_url"] == "https://cdn.example/cover.png"


def test_index_rows_by_feed_episode(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    _write_meta(mdir / "a.metadata.json", feed_id="f1", episode_id="e1")
    rows = build_catalog_rows(root)
    idx = index_rows_by_feed_episode(rows)
    assert ("f1", "e1") in idx
    assert idx[("f1", "e1")].metadata_relative_path.endswith("a.metadata.json")


def test_episode_list_topics_caps_count_and_length() -> None:
    bullets = tuple(f"b{i}" for i in range(10))
    assert episode_list_topics(bullets, max_items=3) == ["b0", "b1", "b2"]
    long_b = "x" * 200
    assert len(episode_list_topics((long_b,), max_len=12)[0]) == 12
    assert episode_list_topics((long_b,), max_len=12)[0].endswith("…")


def test_filter_rows_topic_q_matches_bullet_or_summary_title(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    _write_meta(
        mdir / "a.metadata.json",
        episode_id="1",
        bullets=["climate policy debate", "other"],
    )
    _write_meta(mdir / "b.metadata.json", episode_id="2", bullets=["unrelated"])
    _write_meta(
        mdir / "c.metadata.json",
        episode_id="3",
        episode_title="No bullets",
        bullets=None,
    )
    # title-only row: add summary title via custom write
    (mdir / "d.metadata.json").write_text(
        json.dumps(
            {
                "feed": {"feed_id": "f", "title": "S"},
                "episode": {
                    "episode_id": "4",
                    "title": "T",
                    "published_date": "2024-01-01",
                },
                "summary": {"title": "Quantum computing overview", "bullets": []},
            },
        ),
        encoding="utf-8",
    )
    rows = build_catalog_rows(root)
    f = filter_rows(rows, topic_q="climate")
    assert {r.episode_id for r in f} == {"1"}
    f2 = filter_rows(rows, topic_q="QUANTUM")
    assert {r.episode_id for r in f2} == {"4"}


def test_filter_rows_until_and_has_gi(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    _write_meta(
        mdir / "early.metadata.json",
        episode_id="1",
        published="2024-01-10T00:00:00",
    )
    (mdir / "early.gi.json").write_text("{}", encoding="utf-8")
    _write_meta(
        mdir / "late.metadata.json",
        episode_id="2",
        published="2024-03-20T00:00:00",
    )
    (mdir / "late.gi.json").write_text("{}", encoding="utf-8")
    rows = build_catalog_rows(root)
    f = filter_rows(rows, since="2024-01-01", until="2024-02-01")
    assert {r.episode_id for r in f} == {"1"}
    _write_meta(
        mdir / "nogi.metadata.json",
        episode_id="3",
        published="2024-06-01T00:00:00",
    )
    rows2 = build_catalog_rows(root)
    missing = filter_rows(rows2, has_gi=False)
    assert {r.episode_id for r in missing} == {"3"}
    assert all(not r.has_gi for r in missing)


def test_filter_rows_has_kg(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    _write_meta(mdir / "withkg.metadata.json", episode_id="1", published="2024-01-10T00:00:00")
    (mdir / "withkg.kg.json").write_text("{}", encoding="utf-8")
    _write_meta(mdir / "nokg.metadata.json", episode_id="2", published="2024-02-10T00:00:00")
    (mdir / "nokg.gi.json").write_text("{}", encoding="utf-8")
    rows = build_catalog_rows(root)
    assert {r.episode_id for r in filter_rows(rows, has_kg=True)} == {"1"}
    assert {r.episode_id for r in filter_rows(rows, has_kg=False)} == {"2"}
    assert {r.episode_id for r in filter_rows(rows, has_kg=None)} == {"1", "2"}
    # The two presence filters combine: missing KG but with GI.
    assert {r.episode_id for r in filter_rows(rows, has_kg=False, has_gi=True)} == {"2"}
    assert filter_rows(rows, has_kg=False, has_gi=False) == []


def test_filter_rows_feed_id_empty_string(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    _write_meta(mdir / "a.metadata.json", feed_id="", episode_id="1")
    _write_meta(mdir / "b.metadata.json", feed_id="x", episode_id="2")
    rows = build_catalog_rows(root)
    f = filter_rows(rows, feed_id="")
    assert len(f) == 1 and f[0].episode_id == "1"


def test_slice_page_and_cursor_roundtrip() -> None:
    rows = [type("R", (), {"metadata_relative_path": str(i)})() for i in range(5)]
    page, nxt = slice_page(rows, 0, 2)
    assert len(page) == 2
    assert nxt is not None
    off = decode_catalog_cursor(nxt)
    page2, nxt2 = slice_page(rows, off, 2)
    assert len(page2) == 2
    assert nxt2 is not None
    off2 = decode_catalog_cursor(nxt2)
    page3, nxt3 = slice_page(rows, off2, 10)
    assert len(page3) == 1
    assert nxt3 is None


def test_encode_decode_cursor_zero() -> None:
    assert decode_catalog_cursor(None) == 0
    assert decode_catalog_cursor("") == 0
    assert decode_catalog_cursor("not-valid") == 0
    c = encode_catalog_cursor(3)
    assert decode_catalog_cursor(c) == 3


def _row(
    *,
    summary_title: str | None = None,
    summary_bullets: tuple[str, ...] = (),
    summary_text: str | None = None,
) -> CatalogEpisodeRow:
    return CatalogEpisodeRow(
        metadata_relative_path="m.json",
        feed_id="f",
        feed_title=None,
        episode_id="e",
        episode_title="Ep",
        publish_date=None,
        summary_title=summary_title,
        summary_bullets=summary_bullets,
        summary_text=summary_text,
        gi_relative_path="m.gi.json",
        kg_relative_path="m.kg.json",
        bridge_relative_path="m.bridge.json",
        has_gi=False,
        has_kg=False,
        has_bridge=False,
    )


def test_episode_list_summary_preview_is_the_title_alone() -> None:
    """ONE shape for the card line: the title, never the title plus bullets.

    These three tests asserted a fallback chain — ``"Head — one · two"``, else the bullets, else the
    prose truncated with an ellipsis. Each branch is a different SHAPE, so the same slot rendered a
    headline on one row and a headline-plus-two-bullets on the next. That is the "the line feels
    like it has 2 parts sometimes" report, and it was fixed in ``_card_lede`` while surviving here
    under the same field name on a different endpoint.
    """
    r = _row(summary_title="Head", summary_bullets=("one", "two"))
    assert episode_list_summary_preview(r) == "Head"


def test_episode_list_summary_preview_never_reaches_for_bullets() -> None:
    # No title means no card line. A bullet is a different kind of sentence and reads as one.
    r = _row(summary_bullets=("only",))
    assert episode_list_summary_preview(r) is None


def test_episode_list_summary_preview_never_truncates_the_prose_body() -> None:
    # The prose is the BIG summary; half of it with an ellipsis is not a preview of anything.
    r = _row(summary_text="x" * 250)
    assert episode_list_summary_preview(r) is None


def test_episode_list_summary_preview_matches_the_app_card_builder() -> None:
    """The two builders must not drift apart again — that split is what caused this."""
    from podcast_scraper.server.content_source import _card_lede

    r = _row(summary_title="Head", summary_bullets=("one", "two"), summary_text="body")
    assert episode_list_summary_preview(r) == _card_lede(r)


def test_catalog_row_for_metadata_path_detects_gi_kg(tmp_path: Path) -> None:
    root = tmp_path
    mdir = root / "metadata"
    _write_meta(mdir / "ep.metadata.json")
    (mdir / "ep.gi.json").write_text("{}", encoding="utf-8")
    (mdir / "ep.kg.json").write_text("{}", encoding="utf-8")
    (mdir / "ep.bridge.json").write_text("{}", encoding="utf-8")
    rel = "metadata/ep.metadata.json"
    row = catalog_row_for_metadata_path(root, rel)
    assert row is not None
    assert row.has_gi and row.has_kg
    assert row.has_bridge
    assert row.bridge_relative_path == "metadata/ep.bridge.json"


def test_feed_display_title_by_feed_id_first_nonempty_wins() -> None:
    rows = [
        CatalogEpisodeRow(
            metadata_relative_path="a.json",
            feed_id="f",
            feed_title=None,
            episode_id="1",
            episode_title="A",
            publish_date=None,
            summary_title=None,
            summary_bullets=(),
            summary_text=None,
            gi_relative_path="a.gi.json",
            kg_relative_path="a.kg.json",
            bridge_relative_path="a.bridge.json",
            has_gi=False,
            has_kg=False,
            has_bridge=False,
        ),
        CatalogEpisodeRow(
            metadata_relative_path="b.json",
            feed_id="f",
            feed_title="Podcast Name",
            episode_id="2",
            episode_title="B",
            publish_date=None,
            summary_title=None,
            summary_bullets=(),
            summary_text=None,
            gi_relative_path="b.gi.json",
            kg_relative_path="b.kg.json",
            bridge_relative_path="b.bridge.json",
            has_gi=False,
            has_kg=False,
            has_bridge=False,
        ),
    ]
    assert feed_display_title_by_feed_id(rows) == {"f": "Podcast Name"}


def test_resolve_feed_display_title_prefers_row_then_map() -> None:
    row = CatalogEpisodeRow(
        metadata_relative_path="x.json",
        feed_id="f",
        feed_title="Local",
        episode_id="e",
        episode_title="E",
        publish_date=None,
        summary_title=None,
        summary_bullets=(),
        summary_text=None,
        gi_relative_path="x.gi.json",
        kg_relative_path="x.kg.json",
        bridge_relative_path="x.bridge.json",
        has_gi=False,
        has_kg=False,
        has_bridge=False,
    )
    assert resolve_feed_display_title(row, {"f": "Other"}) == "Local"
    row2 = CatalogEpisodeRow(
        metadata_relative_path="y.json",
        feed_id="f",
        feed_title=None,
        episode_id="e2",
        episode_title="E2",
        publish_date=None,
        summary_title=None,
        summary_bullets=(),
        summary_text=None,
        gi_relative_path="y.gi.json",
        kg_relative_path="y.kg.json",
        bridge_relative_path="y.bridge.json",
        has_gi=False,
        has_kg=False,
        has_bridge=False,
    )
    assert resolve_feed_display_title(row2, {"f": "Shared"}) == "Shared"


def test_aggregate_feeds_carries_the_show_block_and_counts_item_tags(tmp_path: Path) -> None:
    """RFC-136: the newest episode's channel block is the show's; item tags counted per episode."""
    mdir = tmp_path / "metadata"
    blocks = {
        "a": ("2024-01-01T00:00:00", {"fields": {"medium": "old"}, "elements": []}, ["transcript"]),
        "b": (
            "2024-06-01T00:00:00",
            {"fields": {"medium": "podcast"}, "elements": []},
            ["transcript", "chapters"],
        ),
    }
    for name, (published, channel, tags) in blocks.items():
        _write_meta(
            mdir / f"{name}.metadata.json", feed_id="f1", episode_id=name, published=published
        )
        p = mdir / f"{name}.metadata.json"
        doc = json.loads(p.read_text(encoding="utf-8"))
        doc["feed"]["podcast_ns"] = channel
        doc["episode"]["podcast_ns"] = {
            "elements": [{"tag": t, "attrs": {}, "text": None, "children": []} for t in tags],
            "fields": {},
        }
        p.write_text(json.dumps(doc), encoding="utf-8")
    _write_meta(mdir / "c.metadata.json", feed_id="f2", episode_id="c")
    agg = {x["feed_id"]: x for x in aggregate_feeds(build_catalog_rows(tmp_path))}
    assert agg["f1"]["podcast_ns"]["fields"] == {"medium": "podcast"}
    assert agg["f1"]["podcast_ns_episode_tags"] == {"transcript": 2, "chapters": 1}
    assert agg["f2"]["podcast_ns"] is None and agg["f2"]["podcast_ns_episode_tags"] == {}


def test_aggregate_feeds_says_a_show_has_video_when_any_episode_does(tmp_path: Path) -> None:
    """PRD-049 FR1: "a show whose episodes have video says so on its page"."""
    from dataclasses import replace

    mdir = tmp_path / "metadata"
    _write_meta(mdir / "a.metadata.json", feed_id="f1", episode_id="1")
    _write_meta(mdir / "b.metadata.json", feed_id="f1", episode_id="2")
    _write_meta(mdir / "c.metadata.json", feed_id="f2", episode_id="3")
    mp4 = json.dumps(
        [{"type": "video/mp4", "height": 240, "sources": [{"uri": "https://cdn/v.mp4"}]}]
    )
    rows = [
        replace(r, episode_alternates_json=mp4) if r.episode_id == "2" else r
        for r in build_catalog_rows(tmp_path)
    ]
    by = {x["feed_id"]: x["has_video"] for x in aggregate_feeds(rows)}
    assert by == {"f1": True, "f2": False}
    only_video = [
        replace(r, episode_media_type="video/mp4") if r.episode_id == "3" else r for r in rows
    ]
    assert {x["feed_id"]: x["has_video"] for x in aggregate_feeds(only_video)}["f2"] is True


def test_the_title_filter_finds_a_translated_episode_by_its_original_title() -> None:
    """#2776 (Public's review, medium 4): a translated episode is shown by its English title and
    was found only by it; the listener who knows the original finds it by that too, as a
    translated show is (33532db28)."""
    from dataclasses import replace

    translated = replace(
        _row(), episode_title="The river at night", episode_title_original="O rio à noite"
    )
    rows = [translated, replace(_row(), episode_id="other", episode_title="Other")]
    assert [r.episode_id for r in filter_rows(rows, title_q="rio à")] == ["e"]
    assert [r.episode_id for r in filter_rows(rows, title_q="RIVER")] == ["e"]
    assert filter_rows(rows, title_q="nowhere") == []
