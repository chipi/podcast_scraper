"""The catalog from corpus rows: ``CatalogEpisodeRow`` built from ``intents.catalog_items``.

Every field is a value the writers stored, taken by the catalog's own reader for it (public's
type_attrs writer and ``corpus_rows.item_row``), so a row equals the one built from files:

- the item's own fields are its columns and its ``type_attrs`` keys, named after the
  ``CatalogEpisodeRow`` field each one fills;
- the feed fields are the ones this item states (``source_attrs``), as the file catalog reads
  them per episode, not the source's merged row;
- the artwork is the item's and its source's ``artwork_asset_id`` (``assets.path``, the art
  ``db import-assets`` registered), as the ref the artwork URL carries (``art_ref``): a
  registered asset is local art, with no stat of the disk;
- the GI, KG and bridge paths are derived from ``metadata_relative_path`` as the file catalog
  derives them; ``has_gi`` and ``has_kg`` are the item's columns.

One known difference: an episode whose metadata states a date with no time of day is stored at
midnight UTC, so its row has ``published_at`` midnight where the file catalog has ``None``. The
2026-11-24 snapshot has no such episode.

An item with no ``metadata_relative_path`` has no catalog row: every surface keys on it.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Collection, Mapping, Optional, Sequence

from sqlalchemy.engine import Connection

from podcast_scraper.builders.bridge_artifact_paths import bridge_json_path_adjacent_to_metadata
from podcast_scraper.content_types import PODCAST_EPISODE, PODCAST_ONLY
from podcast_scraper.db import intents
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.rss.podcast_ns import tag_names
from podcast_scraper.server.corpus_catalog import (
    _gi_kg_relpaths_from_metadata,
    alternates_json,
    CatalogEpisodeRow,
)
from podcast_scraper.utils.corpus_artwork import art_ref
from podcast_scraper.utils.utc import utc_iso


def _text(attrs: Mapping[str, Any], key: str) -> Optional[str]:
    value = attrs.get(key)
    return value if isinstance(value, str) else None


def _texts(attrs: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = attrs.get(key)
    if not isinstance(value, list):
        return ()
    return tuple(v for v in value if isinstance(v, str))


def _int(attrs: Mapping[str, Any], key: str) -> Optional[int]:
    value = attrs.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _licence_json(licence: Any) -> Optional[str]:
    """The episode's licence record as the file catalog states it (``corpus_catalog.
    _episode_licence``): the stored record as JSON, keys sorted."""
    if not isinstance(licence, dict):
        return None
    return json.dumps(licence, ensure_ascii=False, sort_keys=True)


def _publish_date(published_at: Optional[datetime]) -> Optional[str]:
    if published_at is None:
        return None
    return published_at.astimezone(timezone.utc).date().isoformat()


def catalog_row(item: Mapping[str, Any]) -> Optional[CatalogEpisodeRow]:
    """The catalog row of one ``intents.catalog_items`` row, or ``None`` when it names no
    metadata path."""
    attrs: Mapping[str, Any] = item.get("type_attrs") or {}
    stated: Mapping[str, Any] = item.get("source_attrs") or {}
    feed: Mapping[str, Any] = stated.get("type_attrs") or {}
    relpath = _text(attrs, "metadata_relative_path")
    if not relpath:
        return None
    gi_rel, kg_rel = _gi_kg_relpaths_from_metadata(relpath)
    content_type = str(item.get("content_type") or PODCAST_EPISODE)
    # The artwork route serves the Player's catalog, podcasts: another type's local art would be a
    # broken image, so its row names none.
    podcast = content_type == PODCAST_EPISODE
    return CatalogEpisodeRow(
        content_type=content_type,
        metadata_relative_path=relpath,
        feed_id=item.get("raw_feed_id") or "",
        feed_title=_text(stated, "title"),
        episode_id=item.get("external_item_id"),
        episode_title=item["title"],
        publish_date=_publish_date(item.get("published_at")),
        summary_title=_text(attrs, "summary_title"),
        summary_bullets=_texts(attrs, "summary_bullets"),
        summary_text=_text(attrs, "summary_text"),
        summary_is_prose=attrs.get("summary_is_prose") is True,
        gi_relative_path=gi_rel,
        kg_relative_path=kg_rel,
        bridge_relative_path=bridge_json_path_adjacent_to_metadata(relpath),
        has_gi=bool(item.get("has_gi")),
        has_kg=bool(item.get("has_kg")),
        has_bridge=attrs.get("has_bridge") is True,
        feed_image_url=_text(feed, "feed_image_url"),
        episode_image_url=_text(attrs, "image_url"),
        duration_seconds=item.get("duration_s"),
        episode_number=_int(attrs, "episode_number"),
        feed_image_local_relpath=art_ref(item.get("feed_art_path")) if podcast else None,
        episode_image_local_relpath=art_ref(item.get("episode_art_path")) if podcast else None,
        feed_rss_url=_text(feed, "feed_rss_url"),
        feed_description=_text(feed, "feed_description"),
        episode_description=_text(attrs, "description"),
        episode_title_original=_text(attrs, "title_original"),
        episode_description_original=_text(attrs, "description_original"),
        feed_title_original=_text(feed, "title_original"),
        feed_description_original=_text(feed, "feed_description_original"),
        feed_category_original=_text(feed, "category_original"),
        feed_category=_text(stated, "category"),
        feed_authors=_texts(feed, "feed_authors"),
        feed_language=_text(stated, "language"),
        episode_language=item.get("language"),
        feed_last_updated=_text(feed, "feed_last_updated"),
        feed_licence_json=_text(stated, "licence"),
        episode_licence_json=_licence_json(attrs.get("licence")),
        feed_podcast_ns_json=(
            json.dumps(feed["feed_podcast_ns"], ensure_ascii=False, sort_keys=True)
            if isinstance(feed.get("feed_podcast_ns"), Mapping)
            else None
        ),
        podcast_ns_tags=tuple(tag_names(attrs.get("podcast_ns"))),
        episode_alternates_json=alternates_json(attrs.get("podcast_ns")),
        episode_media_type=_text(attrs, "media_type"),
        published_at=utc_iso(item["published_at"]) if item.get("published_at") else None,
        item_id=item.get("item_id"),
        has_transcript=bool(item.get("has_transcript")),
        has_moments=bool(item.get("has_moments")),
        updated_at=utc_iso(item["updated_at"]) if item.get("updated_at") else None,
        audience=str(item.get("audience") or "review"),
    )


def catalog_from_rows(
    conn: Connection, *, viewer: Viewer, content_types: Collection[str] = PODCAST_ONLY
) -> list[CatalogEpisodeRow]:
    """The catalog of the items of ``content_types`` visible to ``viewer``, in the file catalog's
    order; each row carries its audience."""
    rows = [catalog_row(item) for item in intents.catalog_items(conn, content_types, viewer=viewer)]
    out = [row for row in rows if row is not None]
    out.sort(key=lambda r: r.sort_key())
    return out


def catalog_rows_of(
    conn: Connection,
    *,
    viewer: Viewer,
    slugs: Sequence[str] = (),
    natural_ids: Sequence[str] = (),
    content_types: Collection[str] = PODCAST_ONLY,
) -> list[CatalogEpisodeRow]:
    """:func:`catalog_from_rows`'s rows of these slugs, or these natural ids, in its order: a job's
    few episodes without the whole catalog (prod #46). One statement."""
    if slugs and natural_ids:
        raise ValueError("catalog_rows_of takes slugs or natural ids, not both")
    if slugs:
        items = intents.catalog_items_of_slugs(conn, slugs, viewer=viewer)
    else:
        items = intents.catalog_items_of_natural_ids(conn, natural_ids, viewer=viewer)
    types = set(content_types)
    rows = [catalog_row(item) for item in items if item.get("content_type") in types]
    out = [row for row in rows if row is not None]
    out.sort(key=lambda r: r.sort_key())
    return out
