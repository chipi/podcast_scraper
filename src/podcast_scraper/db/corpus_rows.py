"""The column values of the corpus database's ``sources`` and ``content_items`` rows.

CRFC-005 §3.1.

The one place an item's metadata document becomes those rows: the pipeline's row writer and the
file-to-rows importer both call it, so a row written either way says what the file-era catalog says
about the item today. Like :mod:`podcast_scraper.db.corpus_keys`, every function takes the item's
metadata document (a ``*.metadata.json`` read as a dict), reads no file and no database, and raises
:class:`~podcast_scraper.db.corpus_keys.KeyNotDerivable` when a key is missing.

Which copy of an item is written is the caller's: the newest run per episode
(``search.corpus_scope.discover_metadata_files``) and, for news, the copy that decides the item
(``news_items.current_copies``). Superseded copies are not rows.

What each column comes from (a column changes only with its source):

- ``sources``: ``title``, ``category`` and ``licence`` from the catalog's feed readers
  (``server.corpus_catalog._feed_display_title``, ``_feed_category``, ``_feed_licence``);
  ``language`` from ``languages.feed_language``; each from the newest item that states it
  (:func:`source_row_for`: the catalog's ``aggregate_feeds`` ordered by :func:`newest_key`). A
  news source has no feed block, so these are ``None`` except ``title``: the publisher's name,
  else the URL's host.
- Times: UTC datetimes; one stored with no offset is UTC (:func:`_instant`).
- ``content_items``: ``title`` as the catalog shows it (``_episode_title``, ``"(untitled)"`` when
  missing; a news item's ``title`` as ``news_items.served_item`` gives it); ``duration_s`` from
  ``episode.duration_seconds``; ``language`` from ``languages.episode_language`` (the feed's when
  the episode has none) and a news item's own ``language``; ``editorial_type`` only for news.
- ``served``: :func:`served_for`, one rule over the three flags below and ``rolled_back``
  (corpus_0050's CHECK holds it: served iff not unusable, not withheld, not rolled back and
  ``text_kept``). ``rolled_back`` is no document's: the writers read it from the stored row and
  never write it.
- ``unusable``: ``languages.episode_is_unusable`` (D-44); a news item's top-level ``unusable``.
  ``withheld``: a news item whose ``serveable`` is ``none``. ``text_kept``: ``news_items.
  _text_kept`` (a video page never, a teaser only with a kept class); true for any other type.
- ``type_attrs``: the fields surfaces only display (DECISIONS rule 16). The ones a
  ``CatalogEpisodeRow`` reads are named after its fields (``metadata_relative_path``,
  ``summary_title`` …, and on the source :data:`SOURCE_TYPE_ATTRS`), so the catalog built from rows
  reads them without a mapping. Image paths are stored as the metadata states them; the reader
  checks them on disk, as the catalog does.

Left to others: ``publisher_id`` (the registry's publisher as its org entity,
``corpus_writer.merge_source``) and ``artwork_asset_id`` (``content_items``'s, moved from the
dropped item_cards, corpus_0027) are references the writer resolves to row
ids; ``has_transcript``, ``has_gi``, ``has_kg`` and ``has_moments`` come from the item's other
files, so their stages' writers set them; ``filed_at``, ``period_start``, ``period_end`` and
``observed_at`` have no source in a podcast's or a news item's metadata and stay null
(DECISIONS rule 18).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional, Tuple
from urllib.parse import urlsplit

from sqlalchemy import and_, not_
from sqlalchemy.sql import ColumnElement

from podcast_scraper.content_types import item_content_type
from podcast_scraper.db.corpus_keys import (
    external_item_id,
    is_news,
    item_natural_id,
    item_slug_for,
    raw_feed_id,
    source_natural_id,
)
from podcast_scraper.languages import (
    episode_is_unusable,
    episode_language,
    feed_language,
    UNUSABLE_FIELD,
)
from podcast_scraper.news_items import (
    _site,
    _text_kept,
    EDITORIAL_TYPES,
    F_BYLINE,
    F_EDITORIAL_TYPE,
    F_ITEM_CLASS,
    F_LANGUAGE,
    F_PAYWALLED,
    F_PUBLISHED_AT,
    F_PUBLISHER_ID,
    F_SOURCE_ID,
    F_SOURCE_URL,
    F_SUMMARY,
    F_TEXT_STATUS,
    F_TITLE,
    F_URL,
    NEWS_ARTICLE,
    serveable,
    SERVEABLE_NONE,
)
from podcast_scraper.publishers import Registry
from podcast_scraper.server.corpus_catalog import (
    _episode_title,
    _feed_authors,
    _feed_category,
    _feed_description,
    _feed_display_title,
    _feed_last_updated,
    _feed_licence,
    _feed_rss_url,
    _optional_image_url,
    _optional_non_negative_int,
    _optional_relpath_field,
    _summary_body_text,
    _summary_fields,
)
from podcast_scraper.summarization.summary_prose import prose_summary
from podcast_scraper.translation.english import with_english, with_show_english

logger = logging.getLogger(__name__)

#: ``content_items.served`` (CRFC-005 §3.1). The schema also allows 2, "served and in the newest
#: run"; it is written nowhere, because both of today's catalog shapes are the same rows (a census
#: of snapshot-prod-20261124: 3,522 and 3,522, none in only one).
NOT_SERVED = 0
SERVED = 1

#: The served rule as each flag's value on a served item: :func:`served_from` and
#: :func:`served_clause` both read it, so the Python and the SQL forms cannot drift.
SERVED_WHEN: Mapping[str, bool] = {
    "unusable": False,
    "withheld": False,
    "rolled_back": False,
    "text_kept": True,
}

_EPISODE_TEXT_ATTRS = ("description", "link", "image_url")
_CONTENT_TEXT_ATTRS = ("media_url", "media_type", "media_id")
_NEWS_TEXT_ATTRS = (F_TEXT_STATUS, F_ITEM_CLASS)
#: The news writer's run time, top level on the item (``news.document``).
_F_INGESTED_AT = "ingested_at"


def _str(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _block(doc: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    block = doc.get(name)
    return block if isinstance(block, Mapping) else {}


def _instant(raw: Any) -> Optional[datetime]:
    """An ISO 8601 time as a UTC datetime, or ``None`` when it is missing or unreadable.

    A time stored with no offset is UTC. A podcast's ``published_date`` lost its marker where
    ``email.utils.parsedate_to_datetime`` returns a naive datetime for the zone ``-0000``, which
    RFC 5322 defines as UTC (953 of the 958 such episodes on snapshot-prod-20261124 equal their
    live pubDate). ``processing_timestamp`` was ``datetime.now()`` in a container with no TZ set,
    whose clock is UTC (database, 2026-11-26, against each item's ``licence.retrieved_at``), until
    the pipeline wrote it with ``Z`` (#2588); older files keep the naive form.
    """
    text = _str(raw)
    if text is None:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _source_title(doc: Mapping[str, Any], registry: Optional[Registry]) -> Optional[str]:
    """The source's display name. A podcast: its feed's title, or ``None`` when this episode's
    metadata names none (another episode of the show does: :func:`source_row_for`). A news
    source: the name of the publisher the registry gives the source (``sources:``), else
    ``None``. Never the item's own publisher or URL host: those name the article, and a source
    whose items come from many sites (transport hn) would be named after its newest link."""
    if is_news(doc):
        if registry is None:
            raise ValueError("a news source's title needs the publisher registry")
        sid = _str(doc.get(F_SOURCE_ID))
        publisher = registry.for_source(sid) if sid else None
        return publisher.name if publisher else None
    return _feed_display_title(dict(doc)) or None


def unregistered_source_title(doc: Mapping[str, Any]) -> Optional[str]:
    """The title a news source the registry does not name gets when its row is created: its own
    URL's host (``source_url``, which ``news.document.shape`` writes), else, for an item written
    before that field, the article's site. Never used to change a stored title, so the source is
    not renamed after each link; the caller logs that the source wants registering."""
    host = (urlsplit(str(doc.get(F_SOURCE_URL) or "")).hostname or "").lower()
    host = host[4:] if host.startswith("www.") else host
    return host or _site(doc)


def _unusable_episode(doc: Mapping[str, Any]) -> bool:
    # episode_is_unusable answers None for anything that is not a dict, so a copy is passed.
    return episode_is_unusable(dict(doc)) is not None


def item_flags(doc: Mapping[str, Any]) -> tuple[bool, bool, bool]:
    """``(unusable, withheld, text_kept)`` of the item: the three reasons an item is not served,
    each stored on its own (the rule is :func:`served_from`)."""
    if is_news(doc):
        return (
            doc.get(UNUSABLE_FIELD) is True,
            serveable(doc) == SERVEABLE_NONE,
            _text_kept(doc),
        )
    return _unusable_episode(doc), False, True


def served_from(
    *, unusable: bool, withheld: bool, text_kept: bool, rolled_back: bool = False
) -> int:
    """The one rule: an item is served unless it is unusable, withheld, rolled back or its text is
    not kept. ``rolled_back`` is the stored row's (an operator's, never the document's), so a
    writer passes the stored value and a new item has none."""
    flags = {
        "unusable": unusable,
        "withheld": withheld,
        "rolled_back": rolled_back,
        "text_kept": text_kept,
    }
    return SERVED if all(bool(flags[k]) is v for k, v in SERVED_WHEN.items()) else NOT_SERVED


def served_clause(flags: Mapping[str, Any]) -> ColumnElement[bool]:
    """:func:`served_from` over one SQL expression per flag of :data:`SERVED_WHEN`, for a reader
    that cannot read the stored ``served`` (one flag read as other than stored)."""
    return and_(*(flags[k] if v else not_(flags[k]) for k, v in SERVED_WHEN.items()))


def served_for(doc: Mapping[str, Any]) -> int:
    """Whether a surface may show the item: a podcast episode the pipeline completed (D-44), a news
    item :func:`news_items.is_shown` shows (the same rule, over :func:`item_flags`)."""
    unusable, withheld, text_kept = item_flags(doc)
    return served_from(unusable=unusable, withheld=withheld, text_kept=text_kept)


def source_row(
    doc: Mapping[str, Any],
    *,
    registry: Optional[Registry] = None,
    show: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """The ``sources`` columns as one item's metadata states them, keyed by column name. Items of
    one show can state them differently; :func:`source_row_for` decides between them. A news
    item's source needs ``registry`` (``publishers.load_registry()``) for its title. ``show``, a
    podcast's ``show.translation.json``, puts the English of its name, description and category
    in place of the source's (:func:`with_show_english`, #2776)."""
    podcast = None if is_news(doc) else dict(doc)
    title = _source_title(doc, registry)
    category = _feed_category(podcast) if podcast else None
    type_attrs = _source_type_attrs(podcast) if podcast else {}
    if podcast is not None:
        title, category, type_attrs = with_show_english(title, category, type_attrs, show)
    return {
        "natural_id": source_natural_id(doc),
        "raw_feed_id": raw_feed_id(doc),
        "content_type": item_content_type(dict(doc)),
        "title": title,
        "language": feed_language(podcast) if podcast else None,
        "category": category,
        "licence": _feed_licence(podcast) if podcast else None,
        "type_attrs": type_attrs,
    }


#: The feed fields a ``CatalogEpisodeRow`` reads that no ``sources`` column holds: the keys of
#: ``sources.type_attrs`` (corpus_0010), named after those fields.
SOURCE_TYPE_ATTRS = (
    "feed_rss_url",
    "feed_description",
    "feed_authors",
    "feed_last_updated",
    "feed_image_url",
    "feed_image_local_relpath",
    "feed_podcast_ns",
)

#: A news feed's own attributes, which only its items' KG Source node states (plan row 24, item
#: 11): the ``sources.type_attrs`` key each Source property is stored under, as written.
#: ``corpus_kg.import_kg`` writes them, not the items' ``source_attrs``, so a merge of the source
#: from its items keeps them. ``sources.title`` stays the publisher's name.
KG_SOURCE_ATTRS = {"title": "feed_title", "transport": "transport", "url": "feed_url"}
#: The Source properties the KG writer derives from the content type: not stored.
KG_SOURCE_DERIVED = frozenset({"source_kind"})


def _source_type_attrs(podcast: dict[str, Any]) -> dict[str, Any]:
    feed = _block(podcast, "feed")
    stated = {
        "feed_rss_url": _feed_rss_url(podcast),
        "feed_description": _feed_description(podcast),
        "feed_authors": list(_feed_authors(podcast)) or None,
        "feed_last_updated": _feed_last_updated(podcast),
        "feed_image_url": _optional_image_url(feed.get("image_url")),
        "feed_image_local_relpath": _optional_relpath_field(feed.get("image_local_relpath")),
        "feed_podcast_ns": (
            dict(feed["podcast_ns"]) if isinstance(feed.get("podcast_ns"), Mapping) else None
        ),
    }
    return {key: value for key, value in stated.items() if value is not None}


#: An item that states no readable publish time sorts below every dated one.
NewestKey = Tuple[int, float, str]


def newest_key(published_at: Optional[datetime], natural_id: str) -> NewestKey:
    """The order in which items decide their source's columns: the greater key is newer. Dated
    items above undated ones, then by the UTC instant, then by the greater ``natural_id``, so the
    order never depends on the order items arrive in. The pipeline's row writer
    (``corpus_writer``) compares the same key against the rows it holds."""
    if published_at is None:
        return (0, 0.0, natural_id)
    return (1, published_at.timestamp(), natural_id)


def _newest(doc: Mapping[str, Any]) -> NewestKey:
    raw = doc.get(F_PUBLISHED_AT) if is_news(doc) else _block(doc, "episode").get("published_date")
    return newest_key(_instant(raw), item_natural_id(doc))


def unreadable_times(doc: Mapping[str, Any]) -> tuple[str, ...]:
    """The ``content_items`` time columns the item states but :func:`_instant` cannot read, so
    :func:`item_row` writes them null: ``published_at``, ``ingested_at``. A missing time is not
    listed; only a stated one that is not ISO 8601."""
    if is_news(doc):
        raw = {"published_at": doc.get(F_PUBLISHED_AT), "ingested_at": doc.get(_F_INGESTED_AT)}
    else:
        raw = {
            "published_at": _block(doc, "episode").get("published_date"),
            "ingested_at": _block(doc, "processing").get("processing_timestamp"),
        }
    stated = {
        column: value
        for column, value in raw.items()
        if value is not None and not (isinstance(value, str) and not value.strip())
    }
    return tuple(column for column, value in stated.items() if _instant(value) is None)


#: The ``sources`` columns an item states for its source: what ``content_items.source_attrs``
#: holds (corpus_0008), with its ``type_attrs`` (:data:`SOURCE_TYPE_ATTRS`), so a source row can be
#: merged again from its items' rows.
SOURCE_ATTRS = ("raw_feed_id", "title", "language", "category", "licence")


def source_attrs(
    doc: Mapping[str, Any],
    *,
    registry: Optional[Registry] = None,
    show: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """The item's ``content_items.source_attrs``: the :data:`SOURCE_ATTRS` and ``type_attrs`` of
    its :func:`source_row`."""
    row = source_row(doc, registry=registry, show=show)
    return {**{column: row[column] for column in SOURCE_ATTRS}, "type_attrs": row["type_attrs"]}


def merge_source_attrs(newest_first: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Each of :data:`SOURCE_ATTRS`, and each ``type_attrs`` key, from the first of
    ``newest_first`` that states it (not ``None``): the catalog's rule
    (``corpus_catalog.aggregate_feeds``). The one merge :func:`source_row_for` and the pipeline's
    writer (``corpus_writer``) both use."""
    merged: dict[str, Any] = {column: None for column in SOURCE_ATTRS}
    type_attrs: dict[str, Any] = {}
    for attrs in newest_first:
        for column in SOURCE_ATTRS:
            if merged[column] is None and attrs.get(column) is not None:
                merged[column] = attrs[column]
        for key, value in (attrs.get("type_attrs") or {}).items():
            if key not in type_attrs and value is not None:
                type_attrs[key] = value
    return {**merged, "type_attrs": {key: type_attrs[key] for key in sorted(type_attrs)}}


def source_row_for(
    docs: Iterable[Mapping[str, Any]],
    *,
    registry: Optional[Registry] = None,
    show: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """The ``sources`` columns of the show whose served items are ``docs``:
    :func:`merge_source_attrs` over them in :func:`newest_key` order (newest first)."""
    ordered = sorted(docs, key=_newest, reverse=True)
    rows = [source_row(doc, registry=registry, show=show) for doc in ordered]
    if not rows:
        raise ValueError("a source needs at least one item")
    keys = {(row["natural_id"], row["raw_feed_id"]) for row in rows}
    if len(keys) > 1:
        raise ValueError(f"items of different sources: {sorted(map(str, keys))}")
    first = rows[0]
    merged = merge_source_attrs(rows)
    if merged["title"] is None and is_news(ordered[0]):
        merged["title"] = unregistered_source_title(ordered[0])
        logger.warning(
            "source %s: no registered publisher names it; titled %r from its URL. Register "
            "this source (publishers.yaml sources:)",
            first["natural_id"],
            merged["title"],
        )
    if merged["title"] is None:
        raise ValueError("the metadata names no source title")
    return {"natural_id": first["natural_id"], "content_type": first["content_type"], **merged}


def _summary_short(doc: Mapping[str, Any]) -> Optional[str]:
    """``summary.short_summary`` stripped, ``None`` when it has no text: the search index's
    ``summary_short`` row (``search.rows_source``). ``summary_text`` is ``raw_text`` first, so it
    cannot stand in for it."""
    return _str(_block(doc, "summary").get("short_summary"))


def _catalog_type_attrs(
    doc: Mapping[str, Any], metadata_relpath: str, has_bridge: Optional[bool]
) -> dict[str, Any]:
    podcast = dict(doc)
    episode = _block(doc, "episode")
    summary_title, summary_bullets = _summary_fields(podcast)
    prose = prose_summary(_block(doc, "summary"))
    stated = {
        "metadata_relative_path": metadata_relpath or None,
        "summary_title": summary_title,
        "summary_bullets": summary_bullets or None,
        "summary_text": prose or _summary_body_text(podcast),
        "summary_is_prose": True if prose else None,
        "summary_short": _summary_short(doc),
        "has_bridge": has_bridge,
        "episode_image_local_relpath": _optional_relpath_field(episode.get("image_local_relpath")),
    }
    return {key: value for key, value in stated.items() if value is not None}


def _podcast_type_attrs(
    doc: Mapping[str, Any], metadata_relpath: str, has_bridge: Optional[bool]
) -> dict[str, Any]:
    episode = _block(doc, "episode")
    content = _block(doc, "content")
    attrs: dict[str, Any] = _catalog_type_attrs(doc, metadata_relpath, has_bridge)
    number = _optional_non_negative_int(episode.get("episode_number"))
    if number is not None:
        attrs["episode_number"] = number
    for block, names in ((episode, _EPISODE_TEXT_ATTRS), (content, _CONTENT_TEXT_ATTRS)):
        for name in names:
            value = _str(block.get(name))
            if value is not None:
                attrs[name] = value
    if isinstance(episode.get("licence"), Mapping):
        attrs["licence"] = dict(episode["licence"])
    if isinstance(episode.get("podcast_ns"), Mapping):
        attrs["podcast_ns"] = dict(episode["podcast_ns"])
    # The roster as the metadata writes it (name, role, voices, source per speaker): what the
    # file readers took from content.speakers (plan row 24).
    if isinstance(content.get("speakers"), list):
        attrs["speakers"] = list(content["speakers"])
    return attrs


def _news_type_attrs(doc: Mapping[str, Any]) -> dict[str, Any]:
    own = _block(doc, NEWS_ARTICLE)
    attrs: dict[str, Any] = {"serveable": serveable(doc)}
    url = _str(doc.get(F_URL))
    if url is not None:
        attrs["url"] = url
    paywalled = doc.get(F_PAYWALLED)
    if isinstance(paywalled, bool):
        attrs["paywalled"] = paywalled
    byline = own.get(F_BYLINE)
    if isinstance(byline, list):
        names = [n for n in byline if isinstance(n, str) and n.strip()]
        if names:
            attrs["byline"] = names
    for name in _NEWS_TEXT_ATTRS:
        value = _str(own.get(name))
        if value is not None:
            attrs[name] = value
    if own.get("roundup") is True:
        attrs["roundup"] = True
    # Only false is stored, absent meaning mineable as in the file: the search index leaves an
    # item the source does not let us mine out (news_index.indexable), and every item stored
    # before this (all 1,109 of the 11-29 snapshot say true) keeps its row (database, 2026-12-01).
    if doc.get("mineable") is False:
        attrs["mineable"] = False
    # Facts only the item holds, which a surface serves: its summary (shown when serveable is
    # summary, news_items.served_item's rule) and the registry id of its own publisher, which wins
    # over its source's (962 and 914 of 1,021 shown items of snapshot-prod-20261129).
    for name in (F_SUMMARY, F_PUBLISHER_ID):
        value = _str(doc.get(name))
        if value is not None:
            attrs[name] = value
    return attrs


def item_row(
    doc: Mapping[str, Any],
    *,
    metadata_relpath: str = "",
    has_bridge: Optional[bool] = None,
    translation: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """The ``content_items`` columns the item's metadata decides, keyed by column name.
    ``metadata_relpath`` is the metadata file's path from the served corpus root: an episode's
    ``type_attrs.metadata_relative_path``, and the slug of an episode with no ``episode_id``.
    ``has_bridge`` (whether the bridge file beside the metadata exists) is stored when given, for
    an episode and a news item alike. ``translation``, an episode's ``.translation.json``, puts
    its English title and description in place of the source's (:func:`with_english`)."""
    if is_news(doc):
        own = _block(doc, NEWS_ARTICLE)
        type_attrs = _news_type_attrs(doc)
        if has_bridge is not None:
            type_attrs["has_bridge"] = has_bridge
        editorial = own.get(F_EDITORIAL_TYPE)
        title = _str(doc.get(F_TITLE)) or ""
        published = _instant(doc.get(F_PUBLISHED_AT))
        ingested = _instant(doc.get(_F_INGESTED_AT))
        duration = None
        language = _str(doc.get(F_LANGUAGE))
    else:
        podcast = dict(doc)
        episode = _block(doc, "episode")
        type_attrs = _podcast_type_attrs(doc, metadata_relpath, has_bridge)
        editorial = None
        title, type_attrs = with_english(_episode_title(podcast), type_attrs, translation)
        published = _instant(episode.get("published_date"))
        ingested = _instant(_block(doc, "processing").get("processing_timestamp"))
        duration = _optional_non_negative_int(episode.get("duration_seconds"))
        language = episode_language(podcast)
    unusable, withheld, text_kept = item_flags(doc)
    return {
        "natural_id": item_natural_id(doc),
        "slug": item_slug_for(doc, metadata_relpath=metadata_relpath),
        "external_item_id": external_item_id(doc),
        "content_type": item_content_type(dict(doc)),
        "editorial_type": editorial if editorial in EDITORIAL_TYPES else None,
        "title": title,
        "published_at": published,
        "filed_at": None,
        "period_start": None,
        "period_end": None,
        "observed_at": None,
        "ingested_at": ingested,
        "duration_s": duration,
        "language": language,
        "served": served_from(unusable=unusable, withheld=withheld, text_kept=text_kept),
        "withheld": withheld,
        "unusable": unusable,
        "text_kept": text_kept,
        "type_attrs": type_attrs,
    }
