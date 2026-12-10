"""``sources`` and ``content_items`` column values from an item's metadata (CRFC-005 §3.1)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from podcast_scraper.db.corpus_keys import KeyNotDerivable
from podcast_scraper.db.corpus_rows import (
    item_row,
    merge_source_attrs,
    NOT_SERVED,
    SERVED,
    served_for,
    source_attrs,
    source_row,
    source_row_for,
    unreadable_times,
)
from podcast_scraper.publishers import Publisher, Registry
from podcast_scraper.server.corpus_catalog import catalog_row_for_metadata_path

_FEED_ID = "sha256:" + "ab" * 32
_REGISTRY = Registry(
    publishers=(
        Publisher(id="org:example-times", name="The Example Times", domains=("example.com",)),
    )
)


def _episode(**episode: Any) -> dict[str, Any]:
    block = {
        "title": "An episode",
        "episode_id": "ep-1",
        "guid": "guid-1",
        "published_date": "2026-11-20T08:00:00+00:00",
        "duration_seconds": 1800,
        "language": "en",
    }
    block.update(episode)
    return {
        "feed": {
            "feed_id": _FEED_ID,
            "title": "A show",
            "language": "en-us",
            "category": "Technology",
            "licence": {"status": "declared"},
        },
        "episode": block,
        "content": {
            "media_url": "https://cdn.example/ep1.mp3",
            "media_type": "audio/mpeg",
            "media_id": "m-0001",
        },
        "processing": {"processing_timestamp": "2026-11-21T02:00:00.5"},
    }


def _news(**fields: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "content_type": "news_article",
        "item_id": "item:news_article:0001",
        "source_id": "source:0001",
        "url": "https://www.example.com/a/1",
        "title": "A headline",
        "published_at": "2026-11-22T01:00:09Z",
        "ingested_at": "2026-11-24T06:00:13Z",
        "language": "en",
        "serveable": "summary",
        "news_article": {
            "editorial_type": "analysis",
            "byline": ["A. Writer"],
            "text_status": "full",
        },
    }
    doc.update(fields)
    return doc


def test_an_episode_row_carries_the_catalogs_values() -> None:
    row = item_row(_episode())
    assert row["natural_id"] == "ep-1"
    assert row["external_item_id"] == "guid-1"
    assert row["content_type"] == "podcast_episode"
    assert row["title"] == "An episode"
    assert row["duration_s"] == 1800
    assert row["language"] == "en"
    assert row["published_at"] == datetime(2026, 11, 20, 8, tzinfo=timezone.utc)
    assert row["served"] == SERVED
    assert (row["withheld"], row["unusable"]) == (False, False)
    assert row["editorial_type"] is None
    assert row["type_attrs"]["media_url"] == "https://cdn.example/ep1.mp3"
    assert row["type_attrs"]["media_id"] == "m-0001"  # player reads it per item (database)
    assert "published_at_raw" not in row["type_attrs"]


def test_an_episode_with_no_title_or_language_falls_back_as_the_catalog_does() -> None:
    doc = _episode(language=None)
    del doc["episode"]["title"]
    row = item_row(doc)
    assert row["title"] == "(untitled)"
    assert row["language"] == "en"


def test_a_time_with_no_offset_is_utc() -> None:
    row = item_row(_episode(published_date="2026-09-16T23:05:00"))
    assert row["published_at"] == datetime(2026, 9, 16, 23, 5, tzinfo=timezone.utc)
    assert row["ingested_at"] == datetime(2026, 11, 21, 2, 0, 0, 500000, tzinfo=timezone.utc)
    assert "published_at_raw" not in row["type_attrs"]


def test_a_time_with_an_offset_is_stored_as_utc() -> None:
    published = item_row(_episode(published_date="2026-11-20T21:30:00-05:00"))["published_at"]
    assert published == datetime(2026, 11, 21, 2, 30, tzinfo=timezone.utc)
    assert published.utcoffset() is not None and not published.utcoffset()


def test_an_unreadable_time_stays_null() -> None:
    assert item_row(_episode(published_date="soon"))["published_at"] is None
    assert item_row(_episode(published_date=None))["published_at"] is None


def test_an_unusable_episode_is_not_served() -> None:
    row = item_row(_episode(unusable=True, unusable_reason="translation_incomplete"))
    assert row["served"] == NOT_SERVED
    assert row["unusable"] is True


def test_a_news_row_carries_its_own_fields() -> None:
    row = item_row(_news())
    assert row["natural_id"] == "item:news_article:0001"
    assert row["content_type"] == "news_article"
    assert row["editorial_type"] == "analysis"
    assert row["duration_s"] is None
    assert row["published_at"] == datetime(2026, 11, 22, 1, 0, 9, tzinfo=timezone.utc)
    assert row["served"] == SERVED
    assert row["type_attrs"] == {
        "serveable": "summary",
        "url": "https://www.example.com/a/1",
        "byline": ["A. Writer"],
        "text_status": "full",
    }


def test_only_a_news_item_we_may_not_mine_says_so_in_its_row() -> None:
    assert item_row(_news(mineable=False))["type_attrs"]["mineable"] is False
    assert "mineable" not in item_row(_news(mineable=True))["type_attrs"]
    assert "mineable" not in item_row(_news())["type_attrs"]


def test_a_news_items_has_bridge_is_stored_when_given_as_an_episodes_is() -> None:
    assert item_row(_news(), has_bridge=True)["type_attrs"]["has_bridge"] is True
    assert item_row(_news(), has_bridge=False)["type_attrs"]["has_bridge"] is False
    assert "has_bridge" not in item_row(_news())["type_attrs"]


def test_a_news_item_shown_to_no_one_is_withheld_and_not_served() -> None:
    row = item_row(_news(serveable="none"))
    assert (row["served"], row["withheld"]) == (NOT_SERVED, True)


def test_a_teaser_without_a_kept_class_is_not_served_but_not_withheld() -> None:
    doc = _news()
    doc["news_article"]["text_status"] = "teaser"
    row = item_row(doc)
    assert (row["served"], row["withheld"], row["unusable"]) == (NOT_SERVED, False, False)


def test_a_video_news_item_is_not_text_kept_so_not_served_and_not_withheld() -> None:
    doc = _news()
    doc["news_article"]["text_status"] = "video"
    row = item_row(doc)
    assert (row["text_kept"], row["served"], row["withheld"], row["unusable"]) == (
        False,
        NOT_SERVED,
        False,
        False,
    )


def test_a_teaser_is_text_kept_only_with_a_kept_class() -> None:
    doc = _news()
    doc["news_article"]["text_status"] = "teaser"
    assert item_row(doc)["text_kept"] is False
    doc["news_article"]["item_class"] = "news_summary"
    assert (item_row(doc)["text_kept"], item_row(doc)["served"]) == (True, SERVED)


def test_an_item_that_is_not_news_is_text_kept() -> None:
    assert item_row(_episode())["text_kept"] is True
    assert item_row(_episode(unusable=True))["text_kept"] is True


def test_served_is_the_one_rule_over_the_three_flags() -> None:
    video = _news()
    video["news_article"]["text_status"] = "video"
    for doc in (_episode(), _episode(unusable=True), _news(), _news(serveable="none"), video):
        row = item_row(doc)
        kept = not row["unusable"] and not row["withheld"] and row["text_kept"]
        assert row["served"] == (SERVED if kept else NOT_SERVED)


def test_an_unknown_editorial_type_is_dropped() -> None:
    doc = _news()
    doc["news_article"]["editorial_type"] = "gossip"
    assert item_row(doc)["editorial_type"] is None


def test_served_for_agrees_with_the_row() -> None:
    for doc in (_episode(), _episode(unusable=True), _news(), _news(serveable="none")):
        assert served_for(doc) == item_row(doc)["served"]


def test_a_missing_key_raises() -> None:
    doc = _episode()
    del doc["episode"]["episode_id"]
    with pytest.raises(KeyNotDerivable):
        item_row(doc)


def test_a_podcast_source_row() -> None:
    row = source_row(_episode())
    assert row["raw_feed_id"] == _FEED_ID
    assert row["natural_id"].startswith("podcast:")
    assert row["content_type"] == "podcast_episode"
    assert row["title"] == "A show"
    assert row["language"] == "en"
    assert row["category"] == "Technology"
    assert json.loads(row["licence"]) == {"status": "declared"}


_AGGREGATOR = Registry(
    publishers=(
        Publisher(id="org:example-times", name="The Example Times", domains=("example.com",)),
        Publisher(id="org:link-board", name="Link Board", domains=(), sources=("source:0001",)),
    )
)


def test_a_news_source_is_named_by_the_publisher_the_registry_gives_the_source() -> None:
    """A source whose items link to many sites (transport hn) has one name, whatever its
    newest item links to: an article's publisher or host names the article, not the source."""
    times = _news(url="https://www.example.com/a/1", publisher_id="org:example-times")
    elsewhere = _news(item_id="item:news_article:0002", url="https://zhoujingyu.com/a/2")
    titles = {source_row(doc, registry=_AGGREGATOR)["title"] for doc in (times, elsewhere)}
    assert titles == {"Link Board"}
    row = source_row(times, registry=_AGGREGATOR)
    assert (row["raw_feed_id"], row["language"], row["licence"]) == (None, None, None)


def test_a_news_source_the_registry_does_not_name_has_no_title_from_its_items() -> None:
    assert source_row(_news(), registry=_REGISTRY)["title"] is None
    assert source_row(_news(url="https://zhoujingyu.com/a/2"), registry=_REGISTRY)["title"] is None


def test_an_unregistered_news_source_is_titled_from_its_own_url_and_asks_to_be_registered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Never refused over a title: a source the registry does not name gets its own URL's host
    (``source_url``), else, for an item written before that field, the article's site."""
    feed = "https://hn.algolia.com/api/v1/search_by_date?tags=front_page"
    with caplog.at_level("WARNING"):
        row = source_row_for(
            [_news(url="https://zhoujingyu.com/a/2", source_url=feed)], registry=_REGISTRY
        )
    assert row["title"] == "hn.algolia.com"
    assert "Register this source" in caplog.text
    assert source_row_for([_news()], registry=_REGISTRY)["title"] == "example.com"


def test_a_news_source_needs_the_registry() -> None:
    with pytest.raises(ValueError, match="registry"):
        source_row(_news())


def test_a_show_takes_each_column_from_its_newest_item_that_states_it() -> None:
    old = _episode(episode_id="ep-old", published_date="2026-01-01T00:00:00+00:00")
    new = _episode(episode_id="ep-new", published_date="2026-11-01T00:00:00+00:00")
    new["feed"]["category"] = None
    new["feed"]["licence"] = {"status": "no_explicit_licence_found"}
    old["feed"]["category"] = "Science"
    row = source_row_for([old, new])
    assert json.loads(row["licence"]) == {"status": "no_explicit_licence_found"}
    assert row["category"] == "Science"


def test_an_undated_item_counts_as_oldest() -> None:
    undated = _episode(episode_id="ep-x", published_date=None)
    undated["feed"]["title"] = "Old name"
    dated = _episode(episode_id="ep-y")
    assert source_row_for([undated, dated])["title"] == "A show"


def test_an_item_that_names_no_show_title_takes_its_shows() -> None:
    untitled = _episode(episode_id="ep-new", published_date="2026-11-22T08:00:00+00:00")
    del untitled["feed"]["title"]
    assert source_row(untitled)["title"] is None
    assert source_row_for([untitled, _episode()])["title"] == "A show"
    with pytest.raises(ValueError, match="names no source title"):
        source_row_for([untitled])


def test_items_of_one_day_are_ordered_by_their_utc_instant() -> None:
    morning = _episode(episode_id="ep-b", published_date="2026-11-20T08:00:00+00:00")
    evening = _episode(episode_id="ep-a", published_date="2026-11-20T18:00:00-05:00")
    morning["feed"]["title"] = "Morning"
    evening["feed"]["title"] = "Evening"
    assert source_row_for([morning, evening])["title"] == "Evening"
    assert source_row_for([evening, morning])["title"] == "Evening"


def test_equal_instants_go_to_the_greater_natural_id_whatever_the_order() -> None:
    first = _episode(episode_id="ep-a")
    second = _episode(episode_id="ep-b")
    first["feed"]["title"] = "From a"
    second["feed"]["title"] = "From b"
    assert source_row_for([first, second])["title"] == "From b"
    assert source_row_for([second, first])["title"] == "From b"


def test_a_stated_time_that_cannot_be_read_is_listed_and_a_missing_one_is_not() -> None:
    assert unreadable_times(_episode()) == ()
    assert unreadable_times(_episode(published_date=None)) == ()
    assert unreadable_times(_episode(published_date="  ")) == ()
    assert unreadable_times(_episode(published_date="Tue, 3 Nov 2026 08:00 GMT")) == (
        "published_at",
    )
    assert unreadable_times(_episode(published_date=20261103)) == ("published_at",)
    doc = _episode()
    doc["processing"]["processing_timestamp"] = "yesterday"
    assert unreadable_times(doc) == ("ingested_at",)
    assert item_row(doc)["ingested_at"] is None
    assert unreadable_times(_news(published_at="soon")) == ("published_at",)


def test_a_show_of_items_from_two_sources_is_refused() -> None:
    other = _episode(episode_id="ep-2")
    other["feed"]["feed_id"] = "sha256:" + "cd" * 32
    with pytest.raises(ValueError, match="different sources"):
        source_row_for([_episode(), other])
    with pytest.raises(ValueError, match="at least one"):
        source_row_for([])


def test_an_unusable_episode_read_as_any_mapping_is_not_served() -> None:
    doc = MappingProxyType(_episode(unusable=True, unusable_reason="translation_incomplete"))
    assert served_for(doc) == NOT_SERVED
    assert item_row(doc)["served"] == NOT_SERVED


def test_a_date_alone_reads_as_utc_midnight() -> None:
    published = item_row(_episode(published_date="2026-09-16"))["published_at"]
    assert published == datetime(2026, 9, 16, tzinfo=timezone.utc)


def _full_episode() -> dict[str, Any]:
    doc = _episode(
        description="  The blurb.  ",
        image_url="https://cdn.example/ep1.jpg",
        image_local_relpath="\\.podcast_scraper\\artwork\\ep1.jpg",
        licence={"status": "declared", "url": "https://example/licence"},
        episode_number=7,
    )
    doc["feed"].update(
        url="https://example/feed.xml",
        description="A show about things.",
        authors=["A. Host", "", "B. Host"],
        last_updated="2026-11-20T09:00:00Z",
        image_url="https://cdn.example/show.jpg",
        image_local_relpath="/.podcast_scraper/artwork/show.jpg",
    )
    doc["summary"] = {"title": " Title ", "bullets": [" One ", "", "Two"], "raw_text": " Body "}
    return doc


def test_the_catalog_fields_are_in_type_attrs_under_the_catalogs_names(tmp_path: Any) -> None:
    rel = "feeds/show/run_1/metadata/ep1.metadata.json"
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_full_episode()), encoding="utf-8")
    path.with_name("ep1.bridge.json").write_text("{}", encoding="utf-8")
    cat = catalog_row_for_metadata_path(tmp_path, rel)
    assert cat is not None
    attrs = item_row(_full_episode(), metadata_relpath=rel, has_bridge=True)["type_attrs"]
    for field in (
        "metadata_relative_path",
        "summary_title",
        "summary_text",
        "has_bridge",
        "episode_number",
    ):
        assert attrs[field] == getattr(cat, field), field
    # One key each for what the item states once (corpus_0027): the catalog's field is read from it.
    assert attrs["image_url"] == cat.episode_image_url
    assert attrs["description"] == cat.episode_description
    assert (
        json.dumps(attrs["licence"], ensure_ascii=False, sort_keys=True) == cat.episode_licence_json
    )
    assert not {
        "episode_image_url",
        "episode_description",
        "episode_licence_json",
        "feed_image_local_relpath",
    } & set(attrs)
    assert tuple(attrs["summary_bullets"]) == cat.summary_bullets
    # Stored as stated; the catalog shows them once the file exists (checked at read time).
    assert attrs["episode_image_local_relpath"] == ".podcast_scraper/artwork/ep1.jpg"
    source = source_attrs(_full_episode())["type_attrs"]
    assert source == {
        "feed_rss_url": cat.feed_rss_url,
        "feed_description": cat.feed_description,
        "feed_authors": list(cat.feed_authors),
        "feed_last_updated": cat.feed_last_updated,
        "feed_image_url": cat.feed_image_url,
        "feed_image_local_relpath": ".podcast_scraper/artwork/show.jpg",
    }


def test_a_field_the_metadata_does_not_state_is_left_out() -> None:
    attrs = item_row(_episode())["type_attrs"]
    assert not {"metadata_relative_path", "summary_title", "summary_bullets", "has_bridge"} & set(
        attrs
    )
    assert source_row(_episode())["type_attrs"] == {}


def test_a_shows_type_attrs_take_each_key_from_its_newest_item_that_states_it() -> None:
    old = _full_episode()
    old["episode"].update(episode_id="ep-old", published_date="2026-01-01T00:00:00+00:00")
    new = _episode(episode_id="ep-new", published_date="2026-11-01T00:00:00+00:00")
    new["feed"]["description"] = "Newer blurb."
    row = source_row_for([new, old])
    assert row["type_attrs"]["feed_description"] == "Newer blurb."
    assert row["type_attrs"]["feed_rss_url"] == "https://example/feed.xml"
    assert merge_source_attrs([source_attrs(new), source_attrs(old)]) == {
        key: row[key] for key in merge_source_attrs([]) if key in row
    }


def test_an_episodes_speakers_are_in_type_attrs_as_its_metadata_writes_them() -> None:
    """``content.speakers`` (the roster: name, role, voices, source per speaker) is stored as
    written; import-corpus and the nightly item write both take it from ``item_row``."""
    speakers = [
        {
            "id": "host",
            "name": "Steve Hatherly",
            "role": "host",
            "placed": True,
            "voices": ["SPEAKER_01"],
            "source": "self_intro",
        },
        {"id": "unplaced_1", "name": "Yushun", "role": "guest", "placed": False, "voices": []},
    ]
    doc = _episode()
    doc["content"]["speakers"] = speakers
    assert item_row(doc)["type_attrs"]["speakers"] == speakers
    doc["content"]["speakers"] = []
    assert item_row(doc)["type_attrs"]["speakers"] == []
    assert "speakers" not in item_row(_episode())["type_attrs"]


def test_source_attrs_stored_before_type_attrs_merge_as_none_stated() -> None:
    assert merge_source_attrs([{"title": "A show"}])["type_attrs"] == {}


def test_the_podcasting_2_0_blocks_reach_the_rows_and_both_catalogs_alike(tmp_path) -> None:
    """RFC-136: the channel block lands in ``sources.type_attrs.feed_podcast_ns``, the item's in
    ``content_items.type_attrs.podcast_ns``; the rows catalog reads them as the file catalog does.
    """
    from podcast_scraper.server.catalog_rows import catalog_row

    channel = {
        "elements": [{"tag": "guid", "attrs": {}, "text": "g-1", "children": []}],
        "fields": {"podcast_guid": "g-1"},
    }
    item = {
        "elements": [
            {"tag": "transcript", "attrs": {"url": "u"}, "text": None, "children": []},
            {"tag": "chapters", "attrs": {"url": "c"}, "text": None, "children": []},
        ],
        "fields": {
            "chapters": {"url": "c"},
            "alternates": [{"type": "audio/x-m4a", "sources": [{"uri": "a"}]}],
        },
    }
    doc = _episode()
    doc["feed"]["podcast_ns"] = channel
    doc["episode"]["podcast_ns"] = item
    rel = "metadata/ep1.metadata.json"
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(doc), encoding="utf-8")

    row = item_row(doc, metadata_relpath=rel)
    stated = source_attrs(doc)
    assert row["type_attrs"]["podcast_ns"] == item
    assert stated["type_attrs"]["feed_podcast_ns"] == channel
    assert source_row(doc)["type_attrs"]["feed_podcast_ns"] == channel

    from_files = catalog_row_for_metadata_path(tmp_path, rel)
    from_rows = catalog_row(
        {**row, "raw_feed_id": _FEED_ID, "external_item_id": "ep-1", "source_attrs": stated}
    )
    assert from_files is not None and from_rows is not None
    assert from_rows.podcast_ns_tags == from_files.podcast_ns_tags == ("chapters", "transcript")
    assert from_rows.feed_podcast_ns_json == from_files.feed_podcast_ns_json
    assert from_rows.episode_alternates_json == from_files.episode_alternates_json
    assert json.loads(from_files.episode_alternates_json or "null") == [
        {"type": "audio/x-m4a", "sources": [{"uri": "a"}]}
    ]
    assert json.loads(from_files.feed_podcast_ns_json or "null") == channel


@pytest.mark.parametrize(
    ("episode", "kinds"),
    [("p09_e03", ["video"]), ("p09_e01", [])],
)
def test_a_p09_episode_imports_its_video_into_the_rows(episode: str, kinds: list[str]) -> None:
    """PRD-049 FR1 on the rows path: the fixture's alternates reach ``type_attrs.podcast_ns`` and
    its enclosure type ``type_attrs.media_type``, so the rows catalog says it has video. p09_e03
    lists an MP4 beside its MP3; p09_e01's only file is an MP4 (Round Table China)."""
    from podcast_scraper.server.app_audio_bridge import alternate_sources
    from podcast_scraper.server.catalog_rows import catalog_row

    corpus = Path(__file__).resolve().parents[4] / "tests/fixtures/app-validation-corpus/v3"
    rel = f"feeds/p09/run_20260101-000000/metadata/{episode}.metadata.json"
    doc = json.loads((corpus / rel).read_text(encoding="utf-8"))

    row = item_row(doc, metadata_relpath=rel)
    alternates = row["type_attrs"].get("podcast_ns", {}).get("fields", {}).get("alternates", [])
    assert [a["type"].split("/")[0] for a in alternates if "video" in a["type"]] == kinds
    from_rows = catalog_row(
        {
            **row,
            "raw_feed_id": "p09",
            "external_item_id": episode,
            "source_attrs": source_attrs(doc),
        }
    )
    assert from_rows is not None
    assert alternate_sources(from_rows.episode_alternates_json, from_rows.episode_media_type)[1]


def test_an_item_without_the_namespace_writes_no_block() -> None:
    doc = _episode()
    assert "podcast_ns" not in item_row(doc, metadata_relpath="m.json")["type_attrs"]
    assert "feed_podcast_ns" not in source_attrs(doc)["type_attrs"]
