"""An item's sidecar row, ``item_sidecars`` (corpus_0020): a document a stage reads whole, one per
item and kind, the JSON its sidecar file held.

:func:`put_sidecar` is the one writer: the corpus import calls it with ``replace=False``, and a live
stage (Common's GI stage storing the bridge, database 2026-11-30) with the default.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import item_sidecars


def put_sidecar(
    conn: Connection, item_id: int, kind: str, body: Any, *, replace: bool = True
) -> bool:
    """Write ``body`` as the item's ``kind`` sidecar in the caller's transaction; True when the row
    was written or changed, False when it already held an equal body (as Postgres compares JSONB).

    By default a different stored body is replaced and ``updated_at`` moves. With ``replace=False``
    (the one-shot import) it is refused instead (``importers.corpus_documents.DocumentRefused``),
    and a body JSONB cannot hold (NaN, ``\\u0000``) is ``importers.podcast_modules.NotStorable``,
    so the import's savepoint refuses only that sidecar. The default raises the database's own
    error for one."""
    if not replace:
        from podcast_scraper.db.importers.podcast_modules import _store

        key = {"item_id": item_id, "kind": kind}
        return _store(conn, item_sidecars, "body", key, body, f"item {item_id}'s {kind} sidecar")
    stmt = insert(item_sidecars).values(item_id=item_id, kind=kind, body=body)
    changed = conn.execute(
        stmt.on_conflict_do_update(
            index_elements=[item_sidecars.c.item_id, item_sidecars.c.kind],
            set_={"body": stmt.excluded.body, "updated_at": func.now()},
            where=item_sidecars.c.body.is_distinct_from(stmt.excluded.body),
        ).returning(item_sidecars.c.item_id)
    ).first()
    return changed is not None
