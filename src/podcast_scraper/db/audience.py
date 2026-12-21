"""Who sees a source's items (RFC-138, batch 3 item 4): ``public``, or ``review`` (admins only).

The source row holds it, synced from its feeds.spec entry; each item holds a copy, so the
visibility rule needs no join. A new item takes its source's value when it is inserted, never
the column's default: the nightly's next episode of a public show is public at once.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from sqlalchemy import and_, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import content_items, sources

logger = logging.getLogger(__name__)


#: This process's run: each spec entry's stated audience, by the key its source row is found by
#: (:func:`_key`). A source the run inserts takes it (database's review, 2026-12-10).
_declared: Dict[Tuple[str, str], str] = {}


def _key(entry: Any) -> Tuple[str, str]:
    """A podcast's ``("raw_feed_id", sha256 of its URL)``, any other type's ``("natural_id",
    its source: id)``: the column :func:`_where` matches."""
    from podcast_scraper import content_types
    from podcast_scraper.workflow.metadata_generation import generate_feed_id

    ctype = content_types.content_type(getattr(entry, "content_type", None))
    if ctype.name == content_types.PODCAST_EPISODE:
        return ("raw_feed_id", generate_feed_id(entry.url))
    return ("natural_id", content_types.source_id(ctype, entry.url))


def declare(entries: Iterable[Any]) -> None:
    """Record the run's entries that state an audience, replacing the last run's."""
    _declared.clear()
    for entry in entries:
        stated = getattr(entry, "audience", None)
        if stated is not None:
            _declared[_key(entry)] = stated


def declared_for(row: Mapping[str, Any]) -> Optional[str]:
    """The audience the run's spec states for a new source row (its ``raw_feed_id`` or
    ``natural_id``), or None: the column's ``review``."""
    for column in ("raw_feed_id", "natural_id"):
        value = row.get(column)
        if value is not None and (column, value) in _declared:
            return _declared[(column, value)]
    return None


def of_source(source_id: int) -> Any:
    """The source row's audience, as a scalar subquery for an item's INSERT, so the item and its
    source agree in one statement."""
    return select(sources.c.audience).where(sources.c.source_id == source_id).scalar_subquery()


@dataclass(frozen=True)
class Change:
    """One source whose audience the sync moved (or, in a dry run, would move): the spec entry's
    ``url``, the source's ``natural_id`` and its audience ``before`` and ``after``."""

    url: str
    natural_id: str
    before: str
    after: str
    #: Items whose audience the sync moved (or, in a dry run, would move) to ``after``.
    items: int


@dataclass
class SyncReport:
    """What one sync did: the sources it moved, and the entries it left as they were."""

    changed: List[Change] = field(default_factory=list)
    #: Entries with no ``audience`` (read for now, the operator's amendment to RFC-138 §8 Q8):
    #: their rows keep what is stored.
    unstated: List[str] = field(default_factory=list)
    #: Entries with an audience whose source has no row yet: its first ingest writes it
    #: ``review`` and the next sync settles it.
    not_ingested: List[str] = field(default_factory=list)
    #: Items brought in line with their source's stored audience (or, in a dry run, that would
    #: be), whatever the spec states: an item written by a writer that named none (batch 2's,
    #: after a rollback) took the column's ``review`` on a public show.
    realigned: int = 0

    @property
    def moved(self) -> bool:
        """Whether the sync changed (or would change) who sees anything."""
        return bool(self.changed or self.realigned)


def _where(entry: Any) -> Any:
    """The entry's source row: a podcast by ``raw_feed_id`` (the sha256 of its URL, as the
    pipeline writes it), any other type by its ``source:`` id minted from the entry's URL."""
    column, value = _key(entry)
    return sources.c[column] == value


def sync(conn: Connection, entries: Iterable[Any], *, dry_run: bool = False) -> SyncReport:
    """Each spec entry's audience onto its source row and every item of that source. An entry
    without one, and a source with no entry, keep the source's stored audience; never ``public``
    by absence. Then every item takes its source's audience (:func:`_realign`), whatever the spec
    states. ``dry_run`` reports what would change and writes nothing."""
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
    report.realigned = _realign(conn, dry_run=dry_run)
    return report


def _realign(conn: Connection, *, dry_run: bool) -> int:
    """Every item whose audience is not its source's takes the source's (RFC-138 §2: an item's
    audience is its show's, denormalised); the count. With ``dry_run``, only the count."""
    own = select(sources.c.audience).where(sources.c.source_id == content_items.c.source_id)
    off = content_items.c.audience != own.scalar_subquery()
    if dry_run:
        return len(conn.execute(select(content_items.c.item_id).where(off)).all())
    return int(
        conn.execute(
            update(content_items).where(off).values(audience=own.scalar_subquery())
        ).rowcount
    )


def sync_at_run_start(entries: Iterable[Any]) -> Optional[SyncReport]:
    """The pipeline's sync before it ingests (RFC-138 §2): the spec it runs from onto the rows.
    It also declares the entries, so a source this run inserts takes its entry's audience.
    None without a pipeline database (files mode). A failure is logged and the run goes on: the
    audience route syncs on publish and fails its request instead, so this is the backstop that
    catches a hand-edited spec."""
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.settings import pipeline_is_configured

    entries = list(entries)
    declare(entries)
    if not pipeline_is_configured():
        return None
    try:
        with pipeline_rw_engine().begin() as conn:
            report = sync(conn, entries)
            if report.moved:
                from podcast_scraper.upgrade.rows import bump_corpus_revision

                # What is served changed, as the audience route bumps for it: the catalog token
                # and the projections' inputs must see it (rule 7, last in the transaction).
                bump_corpus_revision(conn)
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
    if report.realigned:
        logger.warning(
            "audience sync: %d items did not match their source's audience and now do",
            report.realigned,
        )
    if report.unstated:
        logger.warning(
            "audience sync: %d feeds.spec entries state no audience; their rows keep what is "
            "stored (stamp the spec: python -m podcast_scraper.rss.audience_stamp)",
            len(report.unstated),
        )
    return report
