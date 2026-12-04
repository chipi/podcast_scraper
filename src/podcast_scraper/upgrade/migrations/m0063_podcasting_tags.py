"""0063 — the Podcasting 2.0 tags of the shows and episodes already stored (RFC-136 §7, on rows).

Ingest keeps every ``podcast:`` tag since RFC-136 step 1 (``rss.podcast_ns``); the episodes stored
before have none. The corpus never kept the RSS it read, so the evidence is the feeds read again,
once, by :func:`snapshot_feeds` (``upgrade feed-snapshot --out DIR``): one file per podcast source
and a ``manifest.json`` with each file's sha256. The migration (``upgrade run --database
--feed-snapshot DIR``) reads only that copy, refuses a file whose hash differs from the manifest,
and calls no network and no model, so its dry run, apply and verify see the same bytes.

For each source in the snapshot:

- ``sources.type_attrs.feed_podcast_ns`` is the channel's block;
- each item the feed still lists, matched by the ``external_item_id`` ingest stored (its
  ``<guid>``, else the id ``generate_episode_id`` derives), gets the item's block in
  ``content_items.type_attrs.podcast_ns``;
- every item of the source gets the channel's block in its own statement of the source,
  ``content_items.source_attrs.type_attrs.feed_podcast_ns``, which the catalog reads.

Only those keys are added; every other key is kept (``verify_rows`` checks it). An item the feed no
longer lists gets no item block; a feed item not in the corpus is ignored (adding episodes is
ingest's job). Undo restores the receipts. Record: ``docs/wip/changes/0063_podcasting_tags.md``.
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET  # nosec B405
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from defusedxml.ElementTree import fromstring as safe_fromstring, ParseError as DefusedXMLParseError
from sqlalchemy import and_, select
from sqlalchemy.engine import Connection, Engine

from ...db.schema import content_items, sources
from ...rss.podcast_ns import podcast_ns_block
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0063_podcasting_tags"
PODCAST = "podcast_episode"
MANIFEST = "manifest.json"
FEED_KEY = "feed_podcast_ns"
ITEM_KEY = "podcast_ns"


def _file_name(natural_id: str) -> str:
    return hashlib.sha256(natural_id.encode("utf-8")).hexdigest()[:24] + ".xml"


def _podcast_sources(conn: Connection) -> List[Tuple[int, str, Optional[str]]]:
    rows = conn.execute(
        select(sources.c.source_id, sources.c.natural_id, sources.c.type_attrs)
        .where(sources.c.content_type == PODCAST)
        .order_by(sources.c.source_id)
    ).all()
    out = []
    for source_id, natural_id, attrs in rows:
        url = (attrs or {}).get("feed_rss_url")
        out.append((int(source_id), str(natural_id), url if isinstance(url, str) else None))
    return out


def snapshot_feeds(engine: Engine, out_dir: Path, *, timeout: int = 60) -> Dict[str, Any]:
    """Read each podcast source's feed once into ``out_dir`` and write the manifest; returns it.
    A feed that fails is listed with its error and no file."""
    from ... import config
    from ...rss import downloader

    out_dir.mkdir(parents=True, exist_ok=True)
    with engine.connect() as conn:
        listed = _podcast_sources(conn)
    entries: Dict[str, Dict[str, Any]] = {}
    for _source_id, natural_id, url in listed:
        entry: Dict[str, Any] = {"url": url}
        entries[natural_id] = entry
        if not url:
            entry["error"] = "the source states no feed URL"
            continue
        failure: List[int] = []
        resp = downloader.fetch_url(url, config.DEFAULT_USER_AGENT, timeout, failure=failure)
        if resp is None:
            entry["error"] = f"fetch failed {failure}"
            continue
        try:
            body = resp.content
        finally:
            resp.close()
        name = _file_name(natural_id)
        (out_dir / name).write_bytes(body)
        entry.update(
            {
                "file": name,
                "sha256": hashlib.sha256(body).hexdigest(),
                "bytes": len(body),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    manifest = {"migration": MIGRATION_ID, "sources": entries}
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
    return manifest


def _read_snapshot(path: str) -> Tuple[Path, Dict[str, Dict[str, Any]]]:
    root = Path(path)
    try:
        manifest = json.loads((root / MANIFEST).read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise RowsRefused(f"{MIGRATION_ID}: {root / MANIFEST} unreadable: {exc}") from exc
    entries = manifest.get("sources")
    if manifest.get("migration") != MIGRATION_ID or not isinstance(entries, dict):
        raise RowsRefused(f"{MIGRATION_ID}: {root / MANIFEST} is not this migration's snapshot")
    for natural_id, entry in sorted(entries.items()):
        if not entry.get("file"):
            continue
        body = (root / entry["file"]).read_bytes()
        if hashlib.sha256(body).hexdigest() != entry.get("sha256"):
            raise RowsRefused(f"{MIGRATION_ID}: {entry['file']} ({natural_id}) changed since read")
    return root, entries


def _channel(body: bytes) -> Optional[ET.Element]:
    try:
        root = safe_fromstring(body)
    except (DefusedXMLParseError, ValueError, TypeError):
        return None
    if root is None:
        return None
    channel: Optional[ET.Element] = root.find("channel")
    if channel is None:
        channel = next(
            (e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("channel")), None
        )
    return channel


def _item_key(item: ET.Element, feed_url: str) -> Optional[str]:
    """The ``external_item_id`` ingest stored for this item: its guid, else the derived id."""
    from ...rss.parser import (
        extract_episode_metadata,
        extract_episode_published_date,
        extract_episode_title,
        extract_item_guid,
    )
    from ...workflow.metadata_generation import generate_episode_id

    guid = extract_item_guid(item)
    if guid:
        return guid
    title, _ = extract_episode_title(item, 0)
    link = extract_episode_metadata(item, feed_url)[2]
    return generate_episode_id(
        feed_url, title, None, extract_episode_published_date(item), link, None
    )


def _with(attrs: Optional[Mapping[str, Any]], key: str, value: Any) -> Dict[str, Any]:
    out = dict(attrs or {})
    out[key] = value
    return out


def _others(attrs: Optional[Mapping[str, Any]], key: str) -> str:
    return json.dumps(
        {k: v for k, v in (attrs or {}).items() if k != key}, sort_keys=True, default=str
    )


@dataclass
class _Expected:
    key: str
    value: Any
    others: str


_COUNTS = (
    "sources",
    "sources_not_in_snapshot",
    "sources_not_fetched",
    "sources_unparseable",
    "sources_with_channel_tags",
    "items",
    "items_matched",
    "items_with_tags",
    "items_not_in_feed",
    "feed_items_not_in_corpus",
)


class PodcastingTagsMigration(RowMigration):
    """0063: the stored shows' and episodes' Podcasting 2.0 blocks, from a snapshot of the feeds."""

    id = MIGRATION_ID
    # One above Common's 0062 (2.8.12): Common's chain runs 0054 = 2.8.4 to 0062 = 2.8.12, and
    # 0055 on rows is 2.8.5. At the cut-over 0063 runs on rows after the import, after 0055.
    to_version = "2.8.13"
    description = "Store the Podcasting 2.0 tags of existing shows and episodes (RFC-136)"

    def __init__(self) -> None:
        self._sources: Dict[int, _Expected] = {}
        self._items: Dict[int, _Expected] = {}
        self._items_feed: Dict[int, _Expected] = {}

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Write the blocks the snapshot gives (``ctx.options["feed_snapshot"]``; refused
        without it)."""
        path = ctx.options.get("feed_snapshot")
        if not path:
            raise RowsRefused(f"{self.id}: give the feed snapshot with --feed-snapshot DIR")
        root, entries = _read_snapshot(str(path))
        self._sources, self._items, self._items_feed = {}, {}, {}
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        for source_id, natural_id, url in _podcast_sources(ctx.conn):
            counts["sources"] += 1
            entry = entries.get(natural_id)
            if entry is None:
                counts["sources_not_in_snapshot"] += 1
                continue
            if not entry.get("file"):
                counts["sources_not_fetched"] += 1
                continue
            channel = _channel((root / entry["file"]).read_bytes())
            if channel is None:
                counts["sources_unparseable"] += 1
                continue
            self._apply_source(ctx, counts, source_id, url or str(entry.get("url") or ""), channel)
        if counts["sources"] and counts["sources"] == counts["sources_not_in_snapshot"]:
            raise RowsRefused(
                f"{self.id}: the snapshot names none of the {counts['sources']} podcast sources: "
                "is it this corpus's?"
            )
        return RowResult(
            message=(
                f"{counts['sources_with_channel_tags']} show(s) and {counts['items_with_tags']} "
                f"episode(s) given their tags, from {root}"
            ),
            counts=counts,
        )

    def _apply_source(
        self,
        ctx: RowContext,
        counts: Dict[str, int],
        source_id: int,
        feed_url: str,
        channel: ET.Element,
    ) -> None:
        block = podcast_ns_block(channel, level="show")
        by_key: Dict[str, ET.Element] = {}
        for element in channel.findall("item"):
            key = _item_key(element, feed_url)
            if key and key not in by_key:
                by_key[key] = element
        if block is not None:
            counts["sources_with_channel_tags"] += 1
            state = ctx.rows.get("sources", source_id=source_id) or {}
            attrs = state.get("type_attrs") or {}
            ctx.rows.update(
                "sources", {"source_id": source_id}, {"type_attrs": _with(attrs, FEED_KEY, block)}
            )
            self._sources[source_id] = _Expected(FEED_KEY, block, _others(attrs, FEED_KEY))
        items = ctx.conn.execute(
            select(content_items.c.item_id, content_items.c.external_item_id)
            .where(
                and_(
                    content_items.c.source_id == source_id,
                    content_items.c.content_type == PODCAST,
                )
            )
            .order_by(content_items.c.item_id)
        ).all()
        seen: set[str] = set()
        for item_id, external_id in items:
            counts["items"] += 1
            listed = by_key.get(str(external_id))
            item_block: Optional[Dict[str, Any]] = None
            if listed is None:
                counts["items_not_in_feed"] += 1
            else:
                counts["items_matched"] += 1
                seen.add(str(external_id))
                item_block = podcast_ns_block(listed, level="episode")
            if item_block is None and block is None:
                continue
            row = ctx.rows.get("content_items", item_id=int(item_id))
            if row is None:
                continue
            values: Dict[str, Any] = {}
            if item_block is not None:
                counts["items_with_tags"] += 1
                item_attrs = row.get("type_attrs") or {}
                values["type_attrs"] = _with(item_attrs, ITEM_KEY, item_block)
                self._items[int(item_id)] = _Expected(
                    ITEM_KEY, item_block, _others(item_attrs, ITEM_KEY)
                )
            if block is not None:
                stated = dict(row.get("source_attrs") or {})
                feed_attrs = stated.get("type_attrs") or {}
                stated["type_attrs"] = _with(feed_attrs, FEED_KEY, block)
                values["source_attrs"] = stated
                self._items_feed[int(item_id)] = _Expected(
                    FEED_KEY, block, _others(feed_attrs, FEED_KEY)
                )
            ctx.rows.update("content_items", {"item_id": int(item_id)}, values)
        counts["feed_items_not_in_corpus"] += len(set(by_key) - seen)

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: each written row holds the block the snapshot gave, and
        every other key of the same JSON is as it was before."""
        bad: List[str] = []
        for source_id, exp in sorted(self._sources.items()):
            attrs = conn.execute(
                select(sources.c.type_attrs).where(sources.c.source_id == source_id)
            ).scalar_one()
            if (attrs or {}).get(exp.key) != exp.value or _others(attrs, exp.key) != exp.others:
                bad.append(f"sources {source_id}")
        item_ids = sorted(set(self._items) | set(self._items_feed))
        for item_id in item_ids:
            attrs, stated = conn.execute(
                select(content_items.c.type_attrs, content_items.c.source_attrs).where(
                    content_items.c.item_id == item_id
                )
            ).one()
            own = self._items.get(item_id)
            if own is not None and (
                (attrs or {}).get(own.key) != own.value or _others(attrs, own.key) != own.others
            ):
                bad.append(f"content_items {item_id} type_attrs")
            show = self._items_feed.get(item_id)
            feed_attrs = (stated or {}).get("type_attrs") or {}
            if show is not None and (
                feed_attrs.get(show.key) != show.value
                or _others(feed_attrs, show.key) != show.others
            ):
                bad.append(f"content_items {item_id} source_attrs")
        if bad:
            return False, f"{len(bad)} row(s) not as written (e.g. {bad[:3]})"
        return True, (
            f"{len(self._sources)} source(s) and {len(item_ids)} item(s) hold their blocks, "
            "other keys unchanged"
        )
