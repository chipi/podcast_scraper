"""Filesystem-backed episode catalog for Corpus Library."""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Collection, Iterable, Mapping, Optional

from podcast_scraper.builders.bridge_artifact_paths import bridge_json_path_adjacent_to_metadata
from podcast_scraper.content_types import (
    asks_other_types,
    is_wanted,
    PODCAST_EPISODE,
    PODCAST_ONLY,
)
from podcast_scraper.languages import (
    episode_is_unusable,
    episode_language as _episode_language,
    feed_language as _feed_language,
)
from podcast_scraper.rss.podcast_ns import tag_names
from podcast_scraper.search.corpus_scope import (
    discover_all_metadata_files,
    discover_metadata_files,
    feed_dir_and_run_segment_from_relpath,
    normalize_feed_id,
    run_recency_epoch,
    source_dir_and_run_segment_from_relpath,
)
from podcast_scraper.summarization.summary_prose import prose_summary
from podcast_scraper.utils.corpus_artwork import art_file
from podcast_scraper.utils.path_validation import (
    normpath_if_under_root,
    safe_relpath_under_corpus_root,
    safe_resolve_directory,
)
from podcast_scraper.utils.utc import parse_stored, utc_iso


def _feed_and_episode_ids(doc: Optional[dict[str, Any]]) -> tuple[Optional[str], Optional[str]]:
    if not doc:
        return None, None
    feed = doc.get("feed")
    episode = doc.get("episode")
    fid: Any = feed.get("feed_id") if isinstance(feed, dict) else None
    eid: Any = episode.get("episode_id") if isinstance(episode, dict) else None
    return normalize_feed_id(fid), eid.strip() if isinstance(eid, str) and eid.strip() else None


def _load_metadata_doc(meta_path: str | Path) -> Optional[dict[str, Any]]:
    ps = str(meta_path)
    try:
        # codeql[py/path-injection] -- callers pass normpath-sanitized strings.
        with open(ps, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return None
    try:
        lower = os.path.basename(ps).lower()
        if lower.endswith((".yaml", ".yml")):
            import yaml

            raw = yaml.safe_load(text)
            return raw if isinstance(raw, dict) else None
        blob = json.loads(text)
        return blob if isinstance(blob, dict) else None
    except Exception:
        return None


def _gi_kg_relpaths_from_metadata(metadata_relpath: str) -> tuple[str, str]:
    mp = metadata_relpath
    if mp.endswith(".metadata.json"):
        base = mp[: -len(".metadata.json")]
        return f"{base}.gi.json", f"{base}.kg.json"
    if mp.endswith(".metadata.yaml"):
        base = mp[: -len(".metadata.yaml")]
        return f"{base}.gi.json", f"{base}.kg.json"
    if mp.endswith(".metadata.yml"):
        base = mp[: -len(".metadata.yml")]
        return f"{base}.gi.json", f"{base}.kg.json"
    stem = os.path.splitext(mp)[0]
    return f"{stem}.gi.json", f"{stem}.kg.json"


def _published_instant(raw: Any) -> Optional[datetime]:
    """A stored publish time with a time of day as an aware UTC datetime (``utils.utc``)."""
    return parse_stored(raw)


def _parse_published_at(raw: Any) -> Optional[str]:
    """The full publish instant as ISO 8601 UTC with ``Z``, or ``None`` when no time is stored."""
    instant = _published_instant(raw)
    return utc_iso(instant) if instant is not None else None


def _parse_publish_date_str(raw: Any) -> Optional[str]:
    """The publish date as ``YYYY-MM-DD``: the UTC day of the stored instant (not the day in the
    publisher's own offset), or a stored date with no time as it is."""
    if raw is None:
        return None
    instant = _published_instant(raw)
    if instant is not None:
        return instant.date().isoformat()
    if isinstance(raw, date):
        return raw.isoformat()
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        if len(s) >= 10 and s[4] == "-" and s[7] == "-":
            try:
                return date.fromisoformat(s[:10]).isoformat()
            except ValueError:
                return None
    return None


def _episode_title(doc: dict[str, Any]) -> str:
    ep = doc.get("episode")
    if isinstance(ep, dict):
        t = ep.get("title")
        if isinstance(t, str) and t.strip():
            return t.strip()
    t2 = doc.get("title")
    if isinstance(t2, str) and t2.strip():
        return t2.strip()
    return "(untitled)"


def _feed_display_title(doc: dict[str, Any]) -> Optional[str]:
    feed = doc.get("feed")
    if isinstance(feed, dict):
        t = feed.get("title")
        if isinstance(t, str) and t.strip():
            return t.strip()
    return None


def _show_english_of(
    metadata_path: str | Path, doc: dict[str, Any]
) -> tuple[Optional[str], Optional[str], Optional[str], dict[str, Any]]:
    """The show's name, description and category as served, English from the feed's
    ``show.translation.json`` as the rows serve them (``translation.english.with_show_english``,
    #2776), and the type_attrs holding each source it replaced (``title_original``,
    ``feed_description_original``, ``category_original``)."""
    from podcast_scraper.translation.english import show_translation, with_show_english

    description = _feed_description(doc)
    title, category, attrs = with_show_english(
        _feed_display_title(doc),
        _feed_category(doc),
        {"feed_description": description} if description else {},
        show_translation(metadata_path),
    )
    return title, attrs.get("feed_description"), category, attrs


def _feed_rss_url(doc: dict[str, Any]) -> Optional[str]:
    feed = doc.get("feed")
    if isinstance(feed, dict):
        u = feed.get("url")
        if isinstance(u, str) and u.strip():
            return u.strip()
    return None


def _feed_description(doc: dict[str, Any]) -> Optional[str]:
    feed = doc.get("feed")
    if isinstance(feed, dict):
        d = feed.get("description")
        if isinstance(d, str) and d.strip():
            return d.strip()
    return None


def _episode_description(doc: dict[str, Any]) -> Optional[str]:
    """The episode's own description from its feed item (already HTML-stripped at ingest), or None.

    Distinct from ``summary_*``: this is the publisher's blurb; the summary is ours. The emails
    show both, the summary labelled as such (operator 2026-10-05)."""
    ep = doc.get("episode")
    if isinstance(ep, dict):
        d = ep.get("description")
        if isinstance(d, str) and d.strip():
            return d.strip()
    return None


def _english_of(
    metadata_path: str | Path, doc: dict[str, Any]
) -> tuple[str, Optional[str], Optional[str], Optional[str]]:
    """The episode's title and description as served: English from the translation file beside
    its transcript, as the rows serve them (``translation.english``, #2776); then the source title
    and description each replaced, or None."""
    from podcast_scraper.translation.english import episode_translation, with_english

    description = _episode_description(doc)
    title, attrs = with_english(
        _episode_title(doc),
        {"description": description} if description else {},
        episode_translation(metadata_path, doc),
    )
    return (
        title,
        attrs.get("description"),
        attrs.get("title_original"),
        attrs.get("description_original"),
    )


def _feed_category(doc: dict[str, Any]) -> Optional[str]:
    """The podcast category from the metadata feed block (BS.1), or None."""
    feed = doc.get("feed")
    if isinstance(feed, dict):
        c = feed.get("category")
        if isinstance(c, str) and c.strip():
            return c.strip()
    return None


def _feed_authors(doc: dict[str, Any]) -> tuple[str, ...]:
    """Feed-level author/host names from the metadata feed block (#2043), de-duped, or empty."""
    feed = doc.get("feed")
    if not isinstance(feed, dict):
        return ()
    raw = feed.get("authors")
    if not isinstance(raw, list):
        return ()
    out: list[str] = []
    for a in raw:
        if isinstance(a, str) and a.strip() and a.strip() not in out:
            out.append(a.strip())
    return tuple(out)


def _feed_last_updated(doc: dict[str, Any]) -> Optional[str]:
    """The feed's last-updated timestamp (lastBuildDate / Atom updated), ISO string, or None."""
    feed = doc.get("feed")
    if isinstance(feed, dict):
        ts = feed.get("last_updated")
        if isinstance(ts, str) and ts.strip():
            return ts.strip()
    return None


def _feed_licence(doc: dict[str, Any]) -> Optional[str]:
    """The feed's licence record (#2325) as stored, re-serialised as JSON so the frozen row stays
    hashable; None when the metadata predates licence capture (read as "not checked")."""
    feed = doc.get("feed")
    if isinstance(feed, dict) and isinstance(feed.get("licence"), dict):
        return json.dumps(feed["licence"], ensure_ascii=False, sort_keys=True)
    return None


def _episode_licence(doc: dict[str, Any]) -> Optional[str]:
    """The episode's OWN licence record (#2325) as JSON -- its ``<podcast:license>``,
    ``<creativeCommons:license>`` and show-note notices -- or None (not checked)."""
    episode = doc.get("episode")
    if isinstance(episode, dict) and isinstance(episode.get("licence"), dict):
        return json.dumps(episode["licence"], ensure_ascii=False, sort_keys=True)
    return None


def _feed_podcast_ns(doc: dict[str, Any]) -> Optional[str]:
    """The channel's Podcasting 2.0 block (RFC-136) as JSON, so the frozen row stays hashable."""
    feed = doc.get("feed")
    if isinstance(feed, dict) and isinstance(feed.get("podcast_ns"), dict):
        return json.dumps(feed["podcast_ns"], ensure_ascii=False, sort_keys=True)
    return None


def _episode_podcast_ns_tags(doc: dict[str, Any]) -> tuple[str, ...]:
    """The Podcasting 2.0 tag names of the episode's item (RFC-136)."""
    episode = doc.get("episode")
    block = episode.get("podcast_ns") if isinstance(episode, dict) else None
    return tuple(tag_names(block))


def alternates_json(block: Any) -> Optional[str]:
    """A ``podcast_ns`` block's ``fields.alternates`` as JSON (RFC-136), or None when it has none;
    JSON so the frozen row stays hashable."""
    fields = block.get("fields") if isinstance(block, dict) else None
    alternates = fields.get("alternates") if isinstance(fields, dict) else None
    if not isinstance(alternates, list) or not alternates:
        return None
    return json.dumps(alternates, ensure_ascii=False, sort_keys=True)


def _episode_media_type(doc: dict[str, Any]) -> Optional[str]:
    content = doc.get("content")
    mime = content.get("media_type") if isinstance(content, dict) else None
    return mime.strip() if isinstance(mime, str) and mime.strip() else None


def _episode_alternates(doc: dict[str, Any]) -> Optional[str]:
    episode = doc.get("episode")
    return alternates_json(episode.get("podcast_ns") if isinstance(episode, dict) else None)


def _optional_image_url(raw: Any) -> Optional[str]:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _optional_non_negative_int(raw: Any) -> Optional[int]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if raw >= 0 else None
    if isinstance(raw, float) and raw.is_integer():
        i = int(raw)
        return i if i >= 0 else None
    return None


def _optional_relpath_field(raw: Any) -> Optional[str]:
    if isinstance(raw, str) and raw.strip():
        s = raw.strip().replace("\\", "/")
        return s.lstrip("/")
    return None


def _verified_artwork_relpath(corpus_root: Path, rel: Optional[str]) -> Optional[str]:
    """Return ``rel`` only when it points at a file under ``CORPUS_ART_REL_PREFIX``, in the art
    store the readers serve (``art_store_dir``)."""
    if not rel:
        return None
    norm = rel.strip().replace("\\", "/").lstrip("/")
    target_str = art_file(corpus_root, norm)
    # codeql[py/path-injection] -- target_str from normpath+startswith in safe_relpath (art_file).
    if not target_str or not os.path.isfile(target_str):
        return None
    return norm


def _visual_fields_from_doc(
    corpus_root: Path,
    doc: dict[str, Any],
) -> tuple[
    Optional[str],
    Optional[str],
    Optional[int],
    Optional[int],
    Optional[str],
    Optional[str],
]:
    """RSS URLs, scalars, and verified on-disk artwork paths from metadata."""
    feed = doc.get("feed")
    ep = doc.get("episode")
    feed_img = _optional_image_url(feed.get("image_url")) if isinstance(feed, dict) else None
    feed_loc_raw = (
        _optional_relpath_field(feed.get("image_local_relpath")) if isinstance(feed, dict) else None
    )
    ep_img = None
    ep_loc_raw = None
    duration: Optional[int] = None
    ep_num: Optional[int] = None
    if isinstance(ep, dict):
        ep_img = _optional_image_url(ep.get("image_url"))
        ep_loc_raw = _optional_relpath_field(ep.get("image_local_relpath"))
        duration = _optional_non_negative_int(ep.get("duration_seconds"))
        ep_num = _optional_non_negative_int(ep.get("episode_number"))
    feed_local = _verified_artwork_relpath(corpus_root, feed_loc_raw)
    ep_local = _verified_artwork_relpath(corpus_root, ep_loc_raw)
    return feed_img, ep_img, duration, ep_num, feed_local, ep_local


def _summary_fields(doc: dict[str, Any]) -> tuple[Optional[str], list[str]]:
    summary = doc.get("summary")
    if not isinstance(summary, dict):
        return None, []
    st = summary.get("title")
    title = st.strip() if isinstance(st, str) and st.strip() else None
    bullets_raw = summary.get("bullets")
    bullets: list[str] = []
    if isinstance(bullets_raw, list):
        for b in bullets_raw:
            if isinstance(b, str) and b.strip():
                bullets.append(b.strip())
    return title, bullets


def _summary_body_text(doc: dict[str, Any]) -> Optional[str]:
    """``raw_text``, else ``short_summary``: what an episode without prose shows (item 64 keeps
    it until the prose is backfilled); the readers put
    :func:`~podcast_scraper.summarization.summary_prose.prose_summary` first."""
    summary = doc.get("summary")
    if not isinstance(summary, dict):
        return None
    raw = summary.get("raw_text")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    short = summary.get("short_summary")
    if isinstance(short, str) and short.strip():
        return short.strip()
    return None


@dataclass(frozen=True)
class CatalogEpisodeRow:
    """One episode row derived from a metadata file."""

    metadata_relative_path: str
    feed_id: str
    feed_title: Optional[str]
    episode_id: Optional[str]
    episode_title: str
    publish_date: Optional[str]
    summary_title: Optional[str]
    summary_bullets: tuple[str, ...]
    summary_text: Optional[str]
    gi_relative_path: str
    kg_relative_path: str
    bridge_relative_path: str
    has_gi: bool
    has_kg: bool
    has_bridge: bool
    feed_image_url: Optional[str] = None
    episode_image_url: Optional[str] = None
    duration_seconds: Optional[int] = None
    episode_number: Optional[int] = None
    feed_image_local_relpath: Optional[str] = None
    episode_image_local_relpath: Optional[str] = None
    feed_rss_url: Optional[str] = None
    feed_description: Optional[str] = None
    episode_description: Optional[str] = None
    #: A translated episode's source title and description, served as English (#2776); None
    #: for an episode in English. Studio shows them beside the English; Player does not.
    episode_title_original: Optional[str] = None
    episode_description_original: Optional[str] = None
    #: The show's source name, description and category when the feed's show.translation.json
    #: gave their English (#2776); None otherwise.
    feed_title_original: Optional[str] = None
    feed_description_original: Optional[str] = None
    feed_category_original: Optional[str] = None
    feed_category: Optional[str] = None
    feed_authors: tuple[str, ...] = ()
    feed_language: Optional[str] = None
    #: This episode's own language (#2176). Distinct from ``feed_language`` because a show
    #: can carry an episode in another language, and because the per-feed override applies
    #: per run rather than to the feed's declared tag.
    episode_language: Optional[str] = None
    feed_last_updated: Optional[str] = None
    #: The feed's licence record (#2325) as JSON, or None (not checked).
    feed_licence_json: Optional[str] = None
    #: The episode's own licence record (#2325) as JSON, or None (not checked).
    episode_licence_json: Optional[str] = None
    #: The channel's Podcasting 2.0 block (RFC-136) as JSON, or None (none, or not read yet).
    feed_podcast_ns_json: Optional[str] = None
    #: The Podcasting 2.0 tag names this episode's item carries (RFC-136), sorted.
    podcast_ns_tags: tuple[str, ...] = ()
    #: The item's ``podcast:alternateEnclosure`` list (RFC-136 typed fields) as JSON, or None.
    episode_alternates_json: Optional[str] = None
    #: The enclosure's MIME type (``content.media_type``), or None: ``video/*`` when the episode's
    #: only file is a video (PRD-049 FR1; one show).
    episode_media_type: Optional[str] = None
    #: The full publish instant, ISO 8601 UTC with ``Z`` (``publish_date`` is its UTC day), or
    #: None when the metadata stores no time of day (operator, 2026-11-26: UTC in the data, local
    #: time only on display).
    published_at: Optional[str] = None
    #: ``summary_text`` is the episode's prose summary, not the text it showed before the prose
    #: (item 64): the OG blurb shows the prose, else the first bullet as before.
    summary_is_prose: bool = False
    #: From the corpus rows (``catalog_rows``); None on a row built from files. ``has_transcript``
    #: is the item's: a transcript document exists. ``has_moments`` is the item's flag the card
    #: writer sets.
    item_id: Optional[int] = None
    has_transcript: Optional[bool] = None
    has_moments: Optional[bool] = None
    #: From the corpus rows: the item's ``updated_at``, ISO 8601 UTC to the microsecond, which every
    #: writer of what the item serves moves (plan row 46); readers key per-item caches on it. None
    #: on a row built from files.
    updated_at: Optional[str] = None
    #: The item's audience (RFC-138): ``review`` rows are shown to an admin only
    #: (``catalog_cache.cached_catalog``'s ``viewer``). A row built from files is ``public``: files
    #: have no audience.
    audience: str = "public"
    #: The item's registered content type; only Studio's catalog holds another than a podcast.
    content_type: str = PODCAST_EPISODE

    @property
    def has_video(self) -> bool:
        """A video enclosure or a video alternate (PRD-049 FR1; plan row 26)."""
        if not (self.episode_alternates_json or self.episode_media_type):
            return False
        from podcast_scraper.server.app_audio_bridge import alternate_sources

        return alternate_sources(self.episode_alternates_json, self.episode_media_type)[1]

    def sort_key(self) -> tuple[int, int, str]:
        """Newest-first: dated episodes before undated; then by ordinal desc; then path."""
        if self.publish_date:
            try:
                d = date.fromisoformat(self.publish_date[:10])
                return (0, -d.toordinal(), self.metadata_relative_path)
            except ValueError:
                pass
        return (1, 0, self.metadata_relative_path)


def build_catalog_rows(
    corpus_root: Path, *, content_types: Collection[str] = PODCAST_ONLY
) -> list[CatalogEpisodeRow]:
    """Scan corpus for ``*.metadata.*`` and build catalog rows (podcast episodes unless
    ``content_types`` asks for others, ADR-177)."""
    root = safe_resolve_directory(corpus_root)
    if root is None:
        return []
    root_s = os.path.normpath(str(root))
    safe_prefix = root_s + os.sep
    rows: list[CatalogEpisodeRow] = []
    for meta_path in discover_metadata_files(root, include_sources=asks_other_types(content_types)):
        try:
            rel = meta_path.relative_to(root).as_posix()
        except ValueError:
            continue
        doc = _load_metadata_doc(str(meta_path))
        if doc is None:
            continue
        # D-44 point 2: an episode the pipeline could not complete appears NOWHERE.
        #
        # THIS COMMENT USED TO CLAIM "one check, in the one function that feeds the app" and that
        # there was "no surface left" — which was wrong. This module has THREE row builders and
        # the other two had no check. Who they feed, enumerated because the first version of this
        # correction got it wrong too and named the capability audit under the single-row builder:
        #
        #   `build_catalog_rows_cumulative` -> `catalog_cache` (so the app's cached catalog),
        #       the operator library and stats endpoints, `capability_audit.measure`, and the
        #       eval ranking scripts;
        #   `catalog_row_for_metadata_path` -> one operator library route and the MCP
        #       catalog/GI tools.
        #
        # So an unusable episode was hidden from one app path and visible on every other, which
        # is #2198's shape surviving in the surfaces nobody looked at. All three check it now.
        #
        # ONE THING THIS DOES NOT FIX, stated because the check makes it complete rather than
        # creating it: NOTHING reports unusable episodes. `episode_is_unusable` has exactly these
        # three readers, all of them filters, so after this an unusable episode is absent from the
        # audit's denominator as well — correct for a coverage metric, and still no surface an
        # operator can ask "what did the pipeline fail to finish".
        if episode_is_unusable(doc) or not is_wanted(doc, content_types):
            continue
        fid_norm, eid = _feed_and_episode_ids(doc)
        feed_id = fid_norm or ""
        feed_title, feed_desc, feed_cat, show_attrs = _show_english_of(meta_path, doc)
        episode_title, episode_desc, title_original, desc_original = _english_of(meta_path, doc)
        ep = doc.get("episode")
        pub_raw = None
        if isinstance(ep, dict):
            pub_raw = ep.get("published_date")
        publish_date = _parse_publish_date_str(pub_raw)
        published_at = _parse_published_at(pub_raw)
        stitle, sbullets = _summary_fields(doc)
        sprose = prose_summary(doc.get("summary"))
        sbody = sprose or _summary_body_text(doc)
        f_img, e_img, dur_s, ep_n, f_loc, e_loc = _visual_fields_from_doc(root, doc)
        feed_url = _feed_rss_url(doc)
        feed_authors = _feed_authors(doc)
        feed_lang = _feed_language(doc)
        feed_updated = _feed_last_updated(doc)
        gi_rel, kg_rel = _gi_kg_relpaths_from_metadata(rel)
        bridge_rel = bridge_json_path_adjacent_to_metadata(rel)
        gi_safe = safe_relpath_under_corpus_root(root, gi_rel)
        kg_safe = safe_relpath_under_corpus_root(root, kg_rel)
        bridge_safe = safe_relpath_under_corpus_root(root, bridge_rel)
        if gi_safe:
            gi_safe = os.path.normpath(gi_safe)
        if kg_safe:
            kg_safe = os.path.normpath(kg_safe)
        if bridge_safe:
            bridge_safe = os.path.normpath(bridge_safe)
        has_gi = bool(gi_safe and gi_safe.startswith(safe_prefix) and os.path.isfile(gi_safe))
        has_kg = bool(kg_safe and kg_safe.startswith(safe_prefix) and os.path.isfile(kg_safe))
        has_bridge = bool(
            bridge_safe and bridge_safe.startswith(safe_prefix) and os.path.isfile(bridge_safe)
        )
        rows.append(
            CatalogEpisodeRow(
                metadata_relative_path=rel,
                feed_id=feed_id,
                feed_title=feed_title,
                episode_id=eid,
                episode_title=episode_title,
                publish_date=publish_date,
                published_at=published_at,
                summary_title=stitle,
                summary_bullets=tuple(sbullets),
                summary_text=sbody,
                summary_is_prose=sprose is not None,
                gi_relative_path=gi_rel,
                kg_relative_path=kg_rel,
                bridge_relative_path=bridge_rel,
                has_gi=has_gi,
                has_kg=has_kg,
                has_bridge=has_bridge,
                feed_image_url=f_img,
                episode_image_url=e_img,
                duration_seconds=dur_s,
                episode_number=ep_n,
                feed_image_local_relpath=f_loc,
                episode_image_local_relpath=e_loc,
                feed_rss_url=feed_url,
                feed_description=feed_desc,
                episode_description=episode_desc,
                episode_title_original=title_original,
                episode_description_original=desc_original,
                feed_title_original=show_attrs.get("title_original"),
                feed_description_original=show_attrs.get("feed_description_original"),
                feed_category_original=show_attrs.get("category_original"),
                feed_category=feed_cat,
                feed_authors=feed_authors,
                feed_language=feed_lang,
                episode_language=_episode_language(doc),
                feed_last_updated=feed_updated,
                feed_licence_json=_feed_licence(doc),
                episode_licence_json=_episode_licence(doc),
                feed_podcast_ns_json=_feed_podcast_ns(doc),
                podcast_ns_tags=_episode_podcast_ns_tags(doc),
                episode_alternates_json=_episode_alternates(doc),
                episode_media_type=_episode_media_type(doc),
            )
        )
    rows.sort(key=lambda r: r.sort_key())
    return rows


def build_catalog_rows_cumulative(
    corpus_root: Path, *, content_types: Collection[str] = PODCAST_ONLY
) -> list[CatalogEpisodeRow]:
    """Cumulative-unique catalog rows across ALL runs (v2.6.1 hotfix #818/#820/#821).

    Walks **every** ``run_*/metadata/*.metadata.json`` file (uses
    :func:`discover_all_metadata_files`) and deduplicates by ``(feed_id, episode_id)``, newest
    run winning (the recency rule below). :func:`build_catalog_rows` reaches the same set through
    :func:`discover_metadata_files`, which applies that rule itself: on snapshot-prod-20261124
    both return the same 3,522 rows.

    Used by the operator-facing library / stats endpoints; index rebuild, digest and
    topic-clusters call :func:`build_catalog_rows`.
    """
    root = safe_resolve_directory(corpus_root)
    if root is None:
        return []
    root_s = os.path.normpath(str(root))
    safe_prefix = root_s + os.sep

    # Build rows for ALL files, then dedupe by (feed_id, episode_id) keeping
    # the row whose metadata_relative_path has the greatest run segment.
    all_rows: list[CatalogEpisodeRow] = []
    for meta_path in discover_all_metadata_files(
        root, include_sources=asks_other_types(content_types)
    ):
        try:
            rel = meta_path.relative_to(root).as_posix()
        except ValueError:
            continue
        doc = _load_metadata_doc(str(meta_path))
        if doc is None:
            continue
        # D-44 point 2, same rule as `build_catalog_rows`: an episode the pipeline could not
        # complete appears NOWHERE — including the operator library and stats this builder feeds.
        if episode_is_unusable(doc) or not is_wanted(doc, content_types):
            continue
        fid_norm, eid = _feed_and_episode_ids(doc)
        feed_id = fid_norm or ""
        feed_title, feed_desc, feed_cat, show_attrs = _show_english_of(meta_path, doc)
        episode_title, episode_desc, title_original, desc_original = _english_of(meta_path, doc)
        ep = doc.get("episode")
        pub_raw = None
        if isinstance(ep, dict):
            pub_raw = ep.get("published_date")
        publish_date = _parse_publish_date_str(pub_raw)
        published_at = _parse_published_at(pub_raw)
        stitle, sbullets = _summary_fields(doc)
        sprose = prose_summary(doc.get("summary"))
        sbody = sprose or _summary_body_text(doc)
        f_img, e_img, dur_s, ep_n, f_loc, e_loc = _visual_fields_from_doc(root, doc)
        feed_url = _feed_rss_url(doc)
        feed_authors = _feed_authors(doc)
        feed_lang = _feed_language(doc)
        feed_updated = _feed_last_updated(doc)
        gi_rel, kg_rel = _gi_kg_relpaths_from_metadata(rel)
        bridge_rel = bridge_json_path_adjacent_to_metadata(rel)
        gi_safe = safe_relpath_under_corpus_root(root, gi_rel)
        kg_safe = safe_relpath_under_corpus_root(root, kg_rel)
        bridge_safe = safe_relpath_under_corpus_root(root, bridge_rel)
        if gi_safe:
            gi_safe = os.path.normpath(gi_safe)
        if kg_safe:
            kg_safe = os.path.normpath(kg_safe)
        if bridge_safe:
            bridge_safe = os.path.normpath(bridge_safe)
        has_gi = bool(gi_safe and gi_safe.startswith(safe_prefix) and os.path.isfile(gi_safe))
        has_kg = bool(kg_safe and kg_safe.startswith(safe_prefix) and os.path.isfile(kg_safe))
        has_bridge = bool(
            bridge_safe and bridge_safe.startswith(safe_prefix) and os.path.isfile(bridge_safe)
        )
        all_rows.append(
            CatalogEpisodeRow(
                metadata_relative_path=rel,
                feed_id=feed_id,
                feed_title=feed_title,
                episode_id=eid,
                episode_title=episode_title,
                publish_date=publish_date,
                published_at=published_at,
                summary_title=stitle,
                summary_bullets=tuple(sbullets),
                summary_text=sbody,
                summary_is_prose=sprose is not None,
                gi_relative_path=gi_rel,
                kg_relative_path=kg_rel,
                bridge_relative_path=bridge_rel,
                has_gi=has_gi,
                has_kg=has_kg,
                has_bridge=has_bridge,
                feed_image_url=f_img,
                episode_image_url=e_img,
                duration_seconds=dur_s,
                episode_number=ep_n,
                feed_image_local_relpath=f_loc,
                episode_image_local_relpath=e_loc,
                feed_rss_url=feed_url,
                feed_description=feed_desc,
                episode_description=episode_desc,
                episode_title_original=title_original,
                episode_description_original=desc_original,
                feed_title_original=show_attrs.get("title_original"),
                feed_description_original=show_attrs.get("feed_description_original"),
                feed_category_original=show_attrs.get("category_original"),
                feed_category=feed_cat,
                feed_authors=feed_authors,
                feed_language=feed_lang,
                episode_language=_episode_language(doc),
                feed_last_updated=feed_updated,
                feed_licence_json=_feed_licence(doc),
                episode_licence_json=_episode_licence(doc),
                feed_podcast_ns_json=_feed_podcast_ns(doc),
                podcast_ns_tags=_episode_podcast_ns_tags(doc),
                episode_alternates_json=_episode_alternates(doc),
                episode_media_type=_episode_media_type(doc),
            )
        )

    # Dedupe by (feed_id, episode_id) with the SHARED central recency rule — newest run wins,
    # newest = run-folder timestamp (mtime fallback for run_append_*). Converges with
    # build_catalog_rows()/discover_metadata_files() so the library and the index can never
    # diverge, and drops the old lexicographic-run-segment tiebreak (which mis-ordered both
    # run_append_* — always sorts after run_<ts> — and counter suffixes run_X_10 < run_X_2).
    def _recency(row: CatalogEpisodeRow) -> tuple[float, str, str]:
        rel = row.metadata_relative_path
        _fd, run_seg = feed_dir_and_run_segment_from_relpath(rel)
        if run_seg is None:
            _sd, run_seg = source_dir_and_run_segment_from_relpath(rel)
        return (run_recency_epoch(root / rel, run_seg or ""), run_seg or "", rel)

    deduped: dict[tuple[str, Optional[str]], CatalogEpisodeRow] = {}
    for row in all_rows:
        key = (row.feed_id, row.episode_id)
        existing = deduped.get(key)
        if existing is None or _recency(row) > _recency(existing):
            deduped[key] = row

    rows = list(deduped.values())
    rows.sort(key=lambda r: r.sort_key())
    return rows


def catalog_row_for_metadata_path(
    corpus_root: Path,
    metadata_relative_path: str,
    *,
    content_types: Collection[str] = PODCAST_ONLY,
) -> Optional[CatalogEpisodeRow]:
    """Build a single catalog row from a metadata relative path (no full corpus scan)."""
    root = corpus_root.resolve()
    root_s = os.path.normpath(str(root))
    safe_prefix = root_s + os.sep
    safe_meta = safe_relpath_under_corpus_root(root, metadata_relative_path)
    if not safe_meta:
        return None
    safe_meta = os.path.normpath(safe_meta)
    if not safe_meta.startswith(safe_prefix) or not os.path.isfile(safe_meta):
        return None
    rel = os.path.relpath(safe_meta, root_s).replace("\\", "/")
    if rel.startswith(".."):
        return None
    doc = _load_metadata_doc(safe_meta)
    if doc is None:
        return None
    # D-44 point 2, same rule as the two scanning builders. This one is reached by the MCP
    # catalog/GI tools and the capability audit, where an unusable episode showing up as a row
    # with empty fields is exactly the "shows up empty instead of not at all" failure.
    if episode_is_unusable(doc) or not is_wanted(doc, content_types):
        return None
    fid_norm, eid = _feed_and_episode_ids(doc)
    feed_id = fid_norm or ""
    feed_title, feed_desc, feed_cat, show_attrs = _show_english_of(safe_meta, doc)
    episode_title, episode_desc, title_original, desc_original = _english_of(safe_meta, doc)
    ep = doc.get("episode")
    pub_raw = None
    if isinstance(ep, dict):
        pub_raw = ep.get("published_date")
    publish_date = _parse_publish_date_str(pub_raw)
    published_at = _parse_published_at(pub_raw)
    stitle, sbullets = _summary_fields(doc)
    sprose = prose_summary(doc.get("summary"))
    sbody = sprose or _summary_body_text(doc)
    f_img, e_img, dur_s, ep_n, f_loc, e_loc = _visual_fields_from_doc(root, doc)
    feed_url = _feed_rss_url(doc)
    feed_authors = _feed_authors(doc)
    feed_lang = _feed_language(doc)
    feed_updated = _feed_last_updated(doc)
    gi_rel, kg_rel = _gi_kg_relpaths_from_metadata(rel)
    bridge_rel = bridge_json_path_adjacent_to_metadata(rel)
    gi_safe = safe_relpath_under_corpus_root(root, gi_rel)
    kg_safe = safe_relpath_under_corpus_root(root, kg_rel)
    bridge_safe = safe_relpath_under_corpus_root(root, bridge_rel)
    if gi_safe:
        gi_safe = os.path.normpath(gi_safe)
    if kg_safe:
        kg_safe = os.path.normpath(kg_safe)
    if bridge_safe:
        bridge_safe = os.path.normpath(bridge_safe)
    has_gi = bool(gi_safe and gi_safe.startswith(safe_prefix) and os.path.isfile(gi_safe))
    has_kg = bool(kg_safe and kg_safe.startswith(safe_prefix) and os.path.isfile(kg_safe))
    has_bridge = bool(
        bridge_safe and bridge_safe.startswith(safe_prefix) and os.path.isfile(bridge_safe)
    )
    return CatalogEpisodeRow(
        metadata_relative_path=rel,
        feed_id=feed_id,
        feed_title=feed_title,
        episode_id=eid,
        episode_title=episode_title,
        publish_date=publish_date,
        published_at=published_at,
        summary_title=stitle,
        summary_bullets=tuple(sbullets),
        summary_text=sbody,
        summary_is_prose=sprose is not None,
        gi_relative_path=gi_rel,
        kg_relative_path=kg_rel,
        bridge_relative_path=bridge_rel,
        has_gi=has_gi,
        has_kg=has_kg,
        has_bridge=has_bridge,
        feed_image_url=f_img,
        episode_image_url=e_img,
        duration_seconds=dur_s,
        episode_number=ep_n,
        feed_image_local_relpath=f_loc,
        episode_image_local_relpath=e_loc,
        feed_rss_url=feed_url,
        feed_description=feed_desc,
        episode_description=episode_desc,
        episode_title_original=title_original,
        episode_description_original=desc_original,
        feed_title_original=show_attrs.get("title_original"),
        feed_description_original=show_attrs.get("feed_description_original"),
        feed_category_original=show_attrs.get("category_original"),
        feed_category=feed_cat,
        feed_authors=feed_authors,
        feed_language=feed_lang,
        episode_language=_episode_language(doc),
        feed_last_updated=feed_updated,
        feed_licence_json=_feed_licence(doc),
        episode_licence_json=_episode_licence(doc),
        feed_podcast_ns_json=_feed_podcast_ns(doc),
        podcast_ns_tags=_episode_podcast_ns_tags(doc),
        episode_alternates_json=_episode_alternates(doc),
        episode_media_type=_episode_media_type(doc),
    )


def index_rows_by_feed_episode(
    rows: Iterable[CatalogEpisodeRow],
) -> dict[tuple[str, str], CatalogEpisodeRow]:
    """Map ``(feed_id, episode_id)`` to catalog row (skips rows without ``episode_id``)."""
    out: dict[tuple[str, str], CatalogEpisodeRow] = {}
    for row in rows:
        if row.episode_id:
            out[(row.feed_id, row.episode_id)] = row
    return out


def index_rows_by_episode_id(
    rows: Iterable[CatalogEpisodeRow],
) -> dict[str, CatalogEpisodeRow]:
    """Map ``episode_id`` to a catalog row (first row wins if duplicates)."""
    out: dict[str, CatalogEpisodeRow] = {}
    for row in rows:
        eid = row.episode_id
        if eid and eid not in out:
            out[eid] = row
    return out


def aggregate_feeds(rows: Iterable[CatalogEpisodeRow]) -> list[dict[str, Any]]:
    """Distinct feeds with optional display title, image URL, and episode counts."""
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        bucket = by_id.setdefault(
            row.feed_id,
            {
                "feed_id": row.feed_id,
                "display_title": None,
                "title_original": None,
                "episode_count": 0,
                "image_url": None,
                "image_local_relpath": None,
                "rss_url": None,
                "description": None,
                "description_original": None,
                "category": None,
                "authors": (),
                "language": None,
                "last_updated": None,
                "licence": None,
                "licence_history": [],
                "podcast_ns": None,
                "podcast_ns_episode_tags": {},
                "has_video": False,
                "audience": "review",
            },
        )
        bucket["episode_count"] = int(bucket["episode_count"]) + 1
        # PRD-049 FR1: a show with video says so on its page; any episode with a video will do.
        if not bucket["has_video"]:
            bucket["has_video"] = row.has_video
        # RFC-138 §6.1: a show is in review until one of its episodes is published.
        if row.audience == "public":
            bucket["audience"] = "public"
        if bucket["display_title"] is None and row.feed_title:
            bucket["display_title"] = row.feed_title
        # #2776: a translated show is found by the name its feed gives too.
        if bucket["title_original"] is None and row.feed_title_original:
            bucket["title_original"] = row.feed_title_original
        if bucket["image_url"] is None and row.feed_image_url:
            bucket["image_url"] = row.feed_image_url
        if bucket["image_local_relpath"] is None and row.feed_image_local_relpath:
            bucket["image_local_relpath"] = row.feed_image_local_relpath
        if bucket["rss_url"] is None and row.feed_rss_url:
            bucket["rss_url"] = row.feed_rss_url.strip() or None
        if bucket["description"] is None and row.feed_description:
            bucket["description"] = row.feed_description.strip() or None
            # #2776: the original of the description shown, so from the same row.
            bucket["description_original"] = row.feed_description_original
        if bucket["category"] is None and row.feed_category:
            bucket["category"] = row.feed_category.strip() or None
        if not bucket["authors"] and row.feed_authors:
            bucket["authors"] = row.feed_authors
        if bucket["language"] is None and row.feed_language:
            bucket["language"] = row.feed_language
        # Newest row wins for last-updated (rows arrive newest-first from the catalog sort).
        if bucket["last_updated"] is None and row.feed_last_updated:
            bucket["last_updated"] = row.feed_last_updated
        # Licence (#2325): the newest episode's record is the show's; every distinct set of
        # declarations seen across episodes is kept with the dates it was read, so a change in
        # what the publisher declares stays visible.
        # RFC-136: the newest episode's channel block is the show's; each item tag counted once
        # per episode that carries it.
        if bucket["podcast_ns"] is None and row.feed_podcast_ns_json:
            bucket["podcast_ns"] = json.loads(row.feed_podcast_ns_json)
        for tag in row.podcast_ns_tags:
            counts = bucket["podcast_ns_episode_tags"]
            counts[tag] = counts.get(tag, 0) + 1
        if row.feed_licence_json:
            record = json.loads(row.feed_licence_json)
            if bucket["licence"] is None:
                bucket["licence"] = record
            _note_licence_version(bucket["licence_history"], record)
    out = list(by_id.values())
    out.sort(key=lambda x: (x["feed_id"] == "", x["feed_id"]))
    return out


def _note_licence_version(history: list[dict[str, Any]], record: dict[str, Any]) -> None:
    """Add ``record`` to ``history`` (distinct declaration sets, newest first), widening the
    first/last-read dates of the set it repeats."""
    key = json.dumps(
        [record.get("status"), record.get("declarations")], ensure_ascii=False, sort_keys=True
    )
    read = record.get("retrieved_at")
    for version in history:
        if version["key"] == key:
            if read and (not version["first_read"] or read < version["first_read"]):
                version["first_read"] = read
            if read and (not version["last_read"] or read > version["last_read"]):
                version["last_read"] = read
            return
    history.append(
        {
            "key": key,
            "status": record.get("status"),
            "declarations": record.get("declarations") or [],
            "first_read": read,
            "last_read": read,
        }
    )


def feed_display_title_by_feed_id(rows: Iterable[CatalogEpisodeRow]) -> dict[str, str]:
    """Map ``feed_id`` -> first non-empty ``feed_title`` (catalog iteration order).

    Matches :func:`aggregate_feeds` so digest/library rows can show a feed name when
    this episode's metadata omitted ``feed.title`` but another episode in the feed
    has it.
    """
    out: dict[str, str] = {}
    for row in rows:
        t = (row.feed_title or "").strip()
        if not t:
            continue
        fid = row.feed_id
        if fid not in out:
            out[fid] = t
    return out


def feed_rss_url_by_feed_id(rows: Iterable[CatalogEpisodeRow]) -> dict[str, str]:
    """Map ``feed_id`` -> first non-empty ``feed_rss_url`` (catalog iteration order)."""
    out: dict[str, str] = {}
    for row in rows:
        u = (row.feed_rss_url or "").strip()
        if not u:
            continue
        fid = row.feed_id
        if fid not in out:
            out[fid] = u
    return out


def feed_description_by_feed_id(rows: Iterable[CatalogEpisodeRow]) -> dict[str, str]:
    """Map ``feed_id`` -> first non-empty ``feed_description`` (catalog iteration order)."""
    out: dict[str, str] = {}
    for row in rows:
        d = (row.feed_description or "").strip()
        if not d:
            continue
        fid = row.feed_id
        if fid not in out:
            out[fid] = d
    return out


def resolve_feed_display_title(
    row: CatalogEpisodeRow,
    by_feed_id: Mapping[str, str],
) -> Optional[str]:
    """Prefer this row's ``feed_title``; else any title indexed for ``row.feed_id``."""
    t = (row.feed_title or "").strip()
    if t:
        return t
    alt = (by_feed_id.get(row.feed_id) or "").strip()
    return alt if alt else None


def resolve_feed_rss_url(
    row: CatalogEpisodeRow,
    by_feed_id: Mapping[str, str],
) -> Optional[str]:
    """Prefer this row's ``feed_rss_url``; else first URL indexed for ``row.feed_id``."""
    u = (row.feed_rss_url or "").strip()
    if u:
        return u
    alt = (by_feed_id.get(row.feed_id) or "").strip()
    return alt if alt else None


def resolve_feed_description(
    row: CatalogEpisodeRow,
    by_feed_id: Mapping[str, str],
) -> Optional[str]:
    """Prefer this row's ``feed_description``; else first description indexed for ``feed_id``."""
    d = (row.feed_description or "").strip()
    if d:
        return d
    alt = (by_feed_id.get(row.feed_id) or "").strip()
    return alt if alt else None


def encode_catalog_cursor(offset: int) -> str:
    """Opaque cursor for offset pagination (Phase 1)."""
    raw = json.dumps({"o": max(0, int(offset))}).encode()
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def decode_catalog_cursor(cursor: Optional[str]) -> int:
    """Decode offset cursor from the episodes API; return ``0`` if missing or invalid."""
    if not cursor or not str(cursor).strip():
        return 0
    pad = "=" * ((4 - len(cursor) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode(str(cursor).strip() + pad)
        data = json.loads(raw.decode("utf-8"))
        o = data.get("o", 0)
        return max(0, int(o))
    except (ValueError, json.JSONDecodeError, TypeError):
        return 0


def episode_list_topics(
    bullets: tuple[str, ...],
    *,
    max_items: int = 4,
    max_len: int = 160,
) -> list[str]:
    """Short labels for Library list pills (from summary bullets)."""
    out: list[str] = []
    for b in bullets[:max_items]:
        s = str(b).strip()
        if not s:
            continue
        if len(s) > max_len:
            s = s[: max_len - 1] + "…"
        out.append(s)
    return out


def episode_list_summary_preview(
    row: CatalogEpisodeRow,
    *,
    max_len: int = 150,
) -> Optional[str]:
    """The episode's ``summary_title`` — the ONE thing that goes in a small space.

    ONE builder, one shape. This used to be a fallback chain of its own: ``"{title} — {bullet} ·
    {bullet}"``, else the bullets, else the prose body truncated with an ellipsis. Every branch is a
    different SHAPE, so the same slot rendered a headline on one row, a headline-plus-two-bullets on
    the next, and half a sentence on a third — which is precisely the "the line feels like it has 2
    parts sometimes" report that got the chain removed from ``_card_lede``
    (``content_source.py``). It survived here, under the same field name, on a different
    endpoint: two functions producing ``summary_preview`` with two contracts.

    So this is now the same rule as ``_card_lede``: the title, or nothing. ``summary.title`` is
    generated for every episode, is short by construction, and is the field written to be read at a
    glance. The bullets and the prose are the BIG summary and belong on surfaces that have room for
    them — never squeezed into a card line.

    A title that merely restates the episode title is still skipped: the row renders that title
    directly above, so echoing it spends the only descriptive line saying nothing new.
    """
    from podcast_scraper.server.content_source import _card_lede

    return _card_lede(row, max_len=max_len)


def filter_rows(
    rows: list[CatalogEpisodeRow],
    *,
    feed_id: Optional[str] = None,
    title_q: Optional[str] = None,
    topic_q: Optional[str] = None,
    since: Optional[str] = None,
    until: Optional[str] = None,
    has_gi: Optional[bool] = None,
    has_kg: Optional[bool] = None,
    has_video: Optional[bool] = None,
) -> list[CatalogEpisodeRow]:
    """Filter catalog rows by feed id, title/topic substrings, publish date range, GI/KG,
    video."""
    out = rows
    if feed_id is not None:
        want = str(feed_id).strip()
        out = [r for r in out if r.feed_id == want]
    if title_q and title_q.strip():
        q = title_q.strip().lower()
        # The original title too: a translated episode is shown by its English one (#2776).
        out = [
            r
            for r in out
            if q in r.episode_title.lower() or q in (r.episode_title_original or "").lower()
        ]
    if topic_q and topic_q.strip():
        tq = topic_q.strip().lower()

        def row_matches_topic(r: CatalogEpisodeRow) -> bool:
            st = r.summary_title
            if isinstance(st, str) and tq in st.lower():
                return True
            return any(tq in str(b).lower() for b in r.summary_bullets)

        out = [r for r in out if row_matches_topic(r)]
    if since and since.strip() and re.match(r"^\d{4}-\d{2}-\d{2}$", since.strip()):
        cutoff = date.fromisoformat(since.strip()[:10])
        filtered: list[CatalogEpisodeRow] = []
        for r in out:
            if not r.publish_date:
                continue
            try:
                d = date.fromisoformat(r.publish_date[:10])
            except ValueError:
                continue
            if d >= cutoff:
                filtered.append(r)
        out = filtered
    if until and until.strip() and re.match(r"^\d{4}-\d{2}-\d{2}$", until.strip()):
        upper = date.fromisoformat(until.strip()[:10])
        capped: list[CatalogEpisodeRow] = []
        for r in out:
            if not r.publish_date:
                continue
            try:
                d = date.fromisoformat(r.publish_date[:10])
            except ValueError:
                continue
            if d <= upper:
                capped.append(r)
        out = capped
    if has_gi is True:
        out = [r for r in out if r.has_gi]
    elif has_gi is False:
        out = [r for r in out if not r.has_gi]
    if has_kg is True:
        out = [r for r in out if r.has_kg]
    elif has_kg is False:
        out = [r for r in out if not r.has_kg]
    if has_video is not None:
        out = [r for r in out if r.has_video is has_video]
    return out


def metadata_candidate_relpaths_from_artifact(relative_path_posix: str) -> list[str]:
    """Sibling metadata paths for corpus-relative ``*.gi`` / ``*.kg`` / ``*.bridge`` JSON paths."""
    r = relative_path_posix.replace("\\", "/").strip()
    if r.endswith(".gi.json"):
        stem = r[: -len(".gi.json")]
    elif r.endswith(".kg.json"):
        stem = r[: -len(".kg.json")]
    elif r.endswith(".bridge.json"):
        stem = r[: -len(".bridge.json")]
    else:
        return []
    return [
        f"{stem}.metadata.json",
        f"{stem}.metadata.yaml",
        f"{stem}.metadata.yml",
    ]


def publish_calendar_date_for_artifact_listing(
    corpus_root: Path,
    relative_path_posix: str,
    mtime_ts: float,
) -> str:
    """Calendar ``YYYY-MM-DD`` for artifact rows (metadata date, else UTC day from mtime)."""
    root = corpus_root.resolve()
    root_s = os.path.normpath(str(root))
    for mp in metadata_candidate_relpaths_from_artifact(relative_path_posix):
        safe = safe_relpath_under_corpus_root(root, mp)
        if not safe:
            continue
        meta_abs = normpath_if_under_root(os.path.normpath(safe), root_s)
        if not meta_abs or not os.path.isfile(meta_abs):
            continue
        doc = _load_metadata_doc(meta_abs)
        if not doc:
            continue
        ep = doc.get("episode")
        if isinstance(ep, dict):
            parsed = _parse_publish_date_str(ep.get("published_date"))
            if parsed:
                return parsed
    dt = datetime.fromtimestamp(mtime_ts, tz=timezone.utc)
    return dt.date().isoformat()


#: Hard ceiling for one catalog page. Matches the ``le=1000`` the route declares, so a
#: caller asking for 1000 gets 1000 (#1654). It was 200 while the route advertised 1000 and
#: the docstring said "limit raised from 200 → 1000" — a caller requesting the full set got a
#: silently truncated page with no error and no indication the cap had been applied. Any
#: reduction here must be reflected in the route's ``le=`` or the two drift apart again.
MAX_CATALOG_PAGE_SIZE = 1000


def slice_page(
    rows: list[CatalogEpisodeRow], offset: int, limit: int
) -> tuple[list[CatalogEpisodeRow], Optional[str]]:
    """Return page slice and next_cursor when more rows exist.

    ``limit`` is honoured up to :data:`MAX_CATALOG_PAGE_SIZE`. Silently reducing a documented
    limit is worse than rejecting it: the caller believes it has the whole set.
    """
    off = max(0, offset)
    lim = max(1, min(MAX_CATALOG_PAGE_SIZE, limit))
    chunk = rows[off : off + lim]
    next_off = off + lim
    next_cur = encode_catalog_cursor(next_off) if next_off < len(rows) else None
    return chunk, next_cur
