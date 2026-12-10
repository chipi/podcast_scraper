"""Who sees a source's items (RFC-138, batch 3 item 4): ``public``, or ``review`` (admins only).

The source row holds it, synced from its feeds.spec entry; each item holds a copy, so the
visibility rule needs no join. A new item takes its source's value when it is inserted, never
the column's default: the nightly's next episode of a public show is public at once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Iterable, List, Optional

from sqlalchemy import and_, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import content_items, sources

logger = logging.getLogger(__name__)


def of_source(source_id: int) -> Any:
    """The source row's audience, as a scalar subquery for an item's INSERT, so the item and its
    source agree in one statement."""
    return select(sources.c.audience).where(sources.c.source_id == source_id).scalar_subquery()


@dataclass(frozen=True)
class Change:
    url: str
    natural_id: str
    before: str
    after: str
    #: Items whose audience the sync moved (or, in a dry run, would move) to ``after``.
    items: int


@dataclass
class SyncReport:
    changed: List[Change] = field(default_factory=list)
    #: Entries with no ``audience`` (read for now, the operator's amendment to RFC-138 §8 Q8):
    #: their rows keep what is stored.
    unstated: List[str] = field(default_factory=list)
    #: Entries with an audience whose source has no row yet: its first ingest writes it
    #: ``review`` and the next sync settles it.
    not_ingested: List[str] = field(default_factory=list)


def _where(entry: Any) -> Any:
    """The entry's source row: a podcast by ``raw_feed_id`` (the sha256 of its URL, as the
    pipeline writes it), any other type by its ``source:`` id minted from the entry's URL."""
    from podcast_scraper import content_types
    from podcast_scraper.workflow.metadata_generation import generate_feed_id

    ctype = content_types.content_type(getattr(entry, "content_type", None))
    if ctype.name == content_types.PODCAST_EPISODE:
        return sources.c.raw_feed_id == generate_feed_id(entry.url)
    return sources.c.natural_id == content_types.source_id(ctype, entry.url)


def sync(conn: Connection, entries: Iterable[Any], *, dry_run: bool = False) -> SyncReport:
    """Each spec entry's audience onto its source row and every item of that source. An entry
    without one, and a source with no entry, keep what is stored; never ``public`` by absence.
    ``dry_run`` reports what would change and writes nothing."""
    report = SyncReport()
    for entry in entries:
        wanted: Optional[str] = getattr(entry, "audience", None)
        if wanted is None:
            report.unstated.append(entry.url)
            continue
        row = conn.execute(
            select(sources.c.source_id, sources.c.natural_id, sources.c.audience).where(
                _where(entry)
            )
        ).first()
        if row is None:
            report.not_ingested.append(entry.url)
            continue
        items_off = and_(
            content_items.c.source_id == row.source_id, content_items.c.audience != wanted
        )
        if dry_run:
            moved = conn.execute(select(content_items.c.item_id).where(items_off)).all()
            items = len(moved)
        else:
            items = conn.execute(
                update(content_items).where(items_off).values(audience=wanted)
            ).rowcount
            if row.audience != wanted:
                conn.execute(
                    update(sources)
                    .where(sources.c.source_id == row.source_id)
                    .values(audience=wanted)
                )
        if row.audience != wanted or items:
            report.changed.append(Change(entry.url, row.natural_id, row.audience, wanted, items))
    return report


def sync_at_run_start(entries: Iterable[Any]) -> Optional[SyncReport]:
    """The pipeline's sync before it ingests (RFC-138 §2): the spec it runs from onto the rows.
    None without a pipeline database (files mode). A failure is logged and the run goes on: the
    audience route syncs on publish and fails its request instead, so this is the backstop that
    catches a hand-edited spec."""
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.settings import pipeline_is_configured

    if not pipeline_is_configured():
        return None
    try:
        with pipeline_rw_engine().begin() as conn:
            report = sync(conn, entries)
    except Exception:  # noqa: BLE001 - the backstop must not stop ingestion
        logger.exception("audience sync: failed; the rows keep what is stored")
        return None
    for c in report.changed:
        logger.info(
            "audience sync: %s (%s) %s -> %s, %d items",
            c.url,
            c.natural_id,
            c.before,
            c.after,
            c.items,
        )
    if report.unstated:
        logger.warning(
            "audience sync: %d feeds.spec entries state no audience; their rows keep what is "
            "stored (stamp the spec: python -m podcast_scraper.rss.audience_stamp)",
            len(report.unstated),
        )
    return report
