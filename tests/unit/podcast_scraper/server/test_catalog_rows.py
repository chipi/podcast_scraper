"""The catalog from corpus rows (server.catalog_rows): each field from its stored value."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from podcast_scraper.server.catalog_rows import catalog_row

RELPATH = "feeds/rss_a/run_1/metadata/0001 - One.metadata.json"


def _item(**fields: Any) -> dict[str, Any]:
    item: dict[str, Any] = {
        "raw_feed_id": "rss_a",
        "external_item_id": "ep-1",
        "title": "One",
        "published_at": datetime(2026, 9, 17, 1, 5, tzinfo=timezone(timedelta(hours=2))),
        "duration_s": 600,
        "language": "en",
        "has_gi": True,
        "has_kg": False,
        "type_attrs": {
            "metadata_relative_path": RELPATH,
            "summary_title": "A lede",
            "summary_bullets": ["First.", "Second."],
            "summary_text": "Body.",
            "has_bridge": True,
            "image_url": "https://img.example/e.jpg",
            "description": "About one.",
            "episode_number": 1,
            "licence": {"spdx": "CC-BY-4.0"},
        },
        "source_attrs": {
            "title": "A show",
            "category": "News",
            "language": "en",
            "licence": '{"spdx": "CC-BY-4.0"}',
            "type_attrs": {
                "feed_rss_url": "https://feed.example/rss",
                "feed_description": "A show about things.",
                "feed_authors": ["Host One"],
                "feed_last_updated": "2026-09-16T23:05:00Z",
                "feed_image_url": "https://img.example/f.jpg",
            },
        },
    }
    item.update(fields)
    return item


def test_a_row_carries_every_field_from_its_stored_value() -> None:
    row = catalog_row(_item())
    assert row is not None
    assert (row.metadata_relative_path, row.feed_id, row.episode_id) == (RELPATH, "rss_a", "ep-1")
    assert (row.feed_title, row.episode_title, row.publish_date) == ("A show", "One", "2026-09-16")
    assert row.published_at == "2026-09-16T23:05:00Z"
    assert row.summary_bullets == ("First.", "Second.")
    assert (row.summary_title, row.summary_text) == ("A lede", "Body.")
    assert row.gi_relative_path.endswith("0001 - One.gi.json")
    assert row.kg_relative_path.endswith("0001 - One.kg.json")
    assert (row.has_gi, row.has_kg, row.has_bridge) == (True, False, True)
    assert (row.duration_seconds, row.episode_number) == (600, 1)
    assert row.feed_authors == ("Host One",)
    assert (row.feed_rss_url, row.feed_last_updated) == (
        "https://feed.example/rss",
        "2026-09-16T23:05:00Z",
    )
    assert (row.feed_category, row.feed_language, row.episode_language) == ("News", "en", "en")
    assert row.feed_licence_json == row.episode_licence_json == '{"spdx": "CC-BY-4.0"}'


def test_an_item_without_a_metadata_path_has_no_row() -> None:
    assert catalog_row(_item(type_attrs={})) is None


def test_a_translated_items_row_carries_its_source_title_and_description() -> None:
    """#2776: the stored title and description are English, the source's beside them."""
    attrs = {
        **_item()["type_attrs"],
        "description": "How trails are built.",
        "title_original": "Senderos que duran",
        "description_original": "Cómo se construyen los senderos.",
    }
    row = catalog_row(_item(title="Trails That Last", type_attrs=attrs))
    assert row is not None
    assert (row.episode_title, row.episode_description) == (
        "Trails That Last",
        "How trails are built.",
    )
    assert (row.episode_title_original, row.episode_description_original) == (
        "Senderos que duran",
        "Cómo se construyen los senderos.",
    )
    english = catalog_row(_item())
    assert english is not None
    assert (english.episode_title_original, english.episode_description_original) == (None, None)


def test_artwork_is_the_registered_asset_as_its_url_ref() -> None:
    """A registered asset (``assets.path`` through ``artwork_asset_id``) is local art, given as
    the corpus-relative ref the artwork URL carries; the type_attrs relpath alone is not read."""
    attrs = {
        **_item()["type_attrs"],
        "episode_image_local_relpath": ".podcast_scraper/corpus-art/sha256/ab/e.jpg",
    }
    stated = _item()["source_attrs"]
    stated["type_attrs"]["feed_image_local_relpath"] = ".podcast_scraper/corpus-art/sha256/ab/f.jpg"
    bare = catalog_row(_item(type_attrs=attrs, source_attrs=stated))
    assert bare is not None
    assert (bare.episode_image_local_relpath, bare.feed_image_local_relpath) == (None, None)
    row = catalog_row(
        _item(
            episode_art_path="corpus-art/sha256/ab/e.jpg",
            feed_art_path="corpus-art/sha256/cd/f.png",
        )
    )
    assert row is not None
    assert row.episode_image_local_relpath == ".podcast_scraper/corpus-art/sha256/ab/e.jpg"
    assert row.feed_image_local_relpath == ".podcast_scraper/corpus-art/sha256/cd/f.png"
    # A person image is not artwork, whatever owner a row names.
    other = catalog_row(_item(episode_art_path="person_images/ann.png"))
    assert other is not None and other.episode_image_local_relpath is None


def test_a_row_carries_its_items_updated_at_to_the_microsecond() -> None:
    """Plan row 46: readers key per-item caches on it, so two writes in one second differ."""
    stamp = datetime(2026, 12, 2, 18, 0, 1, 123456, tzinfo=timezone(timedelta(hours=1)))
    row = catalog_row(_item(updated_at=stamp))
    assert row is not None and row.updated_at == "2026-12-02T17:00:01.123456Z"
    bare = catalog_row(_item())
    assert bare is not None and bare.updated_at is None
