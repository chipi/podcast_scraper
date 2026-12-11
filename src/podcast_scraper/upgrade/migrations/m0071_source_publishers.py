"""0071 — each stored source's ``publisher_id``, from the publisher registry (batch 3, on rows).

Nothing wrote ``sources.publisher_id`` before ``corpus_writer.merge_source`` began to: prod's
2026-12-11 dump holds NULL on all 100 sources, so the rows graph has no ``PUBLISHED_BY`` edge from
a source to its publisher. The writer sets it on an item's sync, a withdrawal and an import; this
migration sets it on every source already stored, with the same rule
(:func:`~podcast_scraper.db.corpus_writer.publisher_entity_id`): the entity row of the publisher
the registry names for the source, else NULL. An entity is never created, and no other column is
written.

The evidence is the registry file in use (``$PODCAST_PUBLISHERS_FILE``, else the shipped sample);
its path and sha256 are in the run's message. A registry that names none of the stored sources is
refused, so the shipped sample cannot pass on prod vacuously. Undo restores the receipts. Record:
``docs/wip/changes/0071_source_publishers.md``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.engine import Connection

from ...db.corpus_writer import publisher_entity_id
from ...db.schema import sources
from ...publishers import load_registry, registry_path
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0071_source_publishers"

_COUNTS = ("sources", "named_by_registry", "set", "cleared", "unchanged", "no_entity_row")


def registry_sha256(path: Path) -> str:
    """The registry file's sha256, for the record; ``missing`` when there is no file."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"


class SourcePublishersMigration(RowMigration):
    """0071: every stored source's ``publisher_id``, as the writer sets it."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0068; 2.8.19 and 2.8.20 are left for 0069 and 0070.
    to_version = "2.8.21"
    description = "Set each source's publisher from the publisher registry"

    def __init__(self) -> None:
        self._expected: Dict[int, Optional[int]] = {}

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Set ``publisher_id`` on every source; refused when the registry names none of them."""
        path = registry_path()
        registry = load_registry(path)
        stored = ctx.conn.execute(
            select(sources.c.source_id, sources.c.natural_id, sources.c.publisher_id).order_by(
                sources.c.source_id
            )
        ).all()
        if stored and not any(registry.for_source(row.natural_id) for row in stored):
            raise RowsRefused(
                f"{self.id}: the registry {path} names none of the {len(stored)} stored sources: "
                "is it this corpus's? (set $PODCAST_PUBLISHERS_FILE)"
            )
        self._expected = {}
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        missing: List[str] = []
        for source_id, natural_id, before in stored:
            counts["sources"] += 1
            publisher = registry.for_source(natural_id)
            want = publisher_entity_id(ctx.conn, registry, natural_id)
            if publisher is not None:
                counts["named_by_registry"] += 1
                if want is None:
                    counts["no_entity_row"] += 1
                    missing.append(publisher.id)
            self._expected[int(source_id)] = want
            if want == before:
                counts["unchanged"] += 1
                continue
            counts["set" if want is not None else "cleared"] += 1
            ctx.rows.update("sources", {"source_id": int(source_id)}, {"publisher_id": want})
        no_entity = f"; no entity row for {sorted(set(missing))}" if missing else ""
        return RowResult(
            message=(
                f"{counts['set']} source(s) given their publisher, {counts['cleared']} cleared, "
                f"from {path} (sha256 {registry_sha256(path)}){no_entity}"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: every source holds the publisher the registry names, as
        its entity row, and every other source holds NULL."""
        held = dict(conn.execute(select(sources.c.source_id, sources.c.publisher_id)).all())
        bad = sorted(sid for sid, want in self._expected.items() if held.get(sid) != want)
        if bad:
            return False, f"{len(bad)} source(s) not as written (e.g. {bad[:3]})"
        named = sum(1 for want in self._expected.values() if want is not None)
        return True, f"{named} source(s) hold their publisher, {len(self._expected) - named} NULL"
