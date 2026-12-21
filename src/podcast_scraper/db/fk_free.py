"""Foreign-key-free copies of the schema's tables, for the readers' per-call aliases.

A ``Table.alias()`` copies its columns on first ``.c`` access, and each copied column with a
foreign key registers SQLAlchemy ``after_parent_attach`` listeners that are garbage the moment
the query is compiled. The readers alias per call: under 32 clients on the e2e corpus the
registrations and their collection were ~10% of the api's CPU (``_collection_gced`` 8.6%,
weakref removal 1.6%; Player's sampler, 2026-12-18). A copy with the same name, schema, column
keys and types but no foreign keys registers none and renders byte-identical SQL.

The copies have no foreign keys, so a join on one must name its onclause: an implicit join
would raise. ``tests/unit/podcast_scraper/db/test_fk_free_aliases.py`` refuses one in the
modules that use them.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Tuple

from sqlalchemy import Column, MetaData, Table

_METADATA = MetaData()
_COPIES: Dict[Tuple[Optional[str], str], Table] = {}
_LOCK = threading.Lock()


def fk_free(table: Any) -> Any:
    """``table``'s foreign-key-free copy to alias; anything not a schema ``Table`` as it is."""
    if not isinstance(table, Table) or table.metadata is _METADATA:
        return table
    key = (table.schema, table.name)
    copy = _COPIES.get(key)
    if copy is None:
        with _LOCK:
            copy = _COPIES.get(key)
            if copy is None:
                copy = _COPIES[key] = Table(
                    table.name,
                    _METADATA,
                    *[
                        Column(
                            c.name,
                            c.type,
                            key=c.key,
                            primary_key=c.primary_key,
                            nullable=c.nullable,
                        )
                        for c in table.c
                    ],
                    schema=table.schema,
                )
    return copy
