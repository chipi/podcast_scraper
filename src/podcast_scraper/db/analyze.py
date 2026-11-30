"""``ANALYZE`` of the corpus tables a bulk write filled.

Autovacuum has not analyzed rows a transaction just committed, so the planner works from the
statistics of before the import: a served KG read was planned at 15.9 s on ``rows=1`` estimates
after a bulk re-import, and runs in 1.4 ms with statistics. The writer names the tables it wrote
in its own transaction (``written_tables``), checks the role may analyze them before it commits
(``require_maintain``), and analyzes them after (``analyze``).
"""

from __future__ import annotations

from typing import Sequence

from sqlalchemy import text
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import CORPUS_SCHEMA


class AnalyzeRefused(RuntimeError):
    """The role may not ``ANALYZE`` a table it wrote: ``ANALYZE`` would only warn and skip it."""


def written_tables(conn: Connection) -> list[str]:
    """The ``corpus`` tables this transaction inserted into or updated, by name. Read before the
    commit: ``pg_stat_xact_user_tables`` is the transaction's own counters."""
    rows = conn.execute(
        text(
            "SELECT relname FROM pg_stat_xact_user_tables "
            "WHERE schemaname = :schema AND n_tup_ins + n_tup_upd > 0 ORDER BY relname"
        ),
        {"schema": CORPUS_SCHEMA},
    )
    return [str(name) for (name,) in rows]


def require_maintain(conn: Connection, tables: Sequence[str]) -> None:
    """Raise :class:`AnalyzeRefused` unless the role may ``ANALYZE`` every table: the owner, or
    ``MAINTAIN``. Without it Postgres skips the table with a warning, and a skipped table is the
    bad plan this module exists to prevent."""
    for name in tables:
        # By oid: a name lookup raises when the role has no USAGE on the schema, which is the
        # same refusal in a worse message.
        if not conn.execute(
            text(
                "SELECT has_table_privilege(c.oid, 'MAINTAIN') FROM pg_class c "
                "JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE n.nspname = :schema AND c.relname = :name"
            ),
            {"schema": CORPUS_SCHEMA, "name": name},
        ).scalar_one():
            raise AnalyzeRefused(
                f"this role cannot ANALYZE {CORPUS_SCHEMA}.{name} (GRANT MAINTAIN)"
            )


def analyze(conn: Connection, tables: Sequence[str]) -> int:
    """``ANALYZE`` each table; returns how many. The caller commits."""
    for name in tables:
        conn.execute(text(f'ANALYZE "{CORPUS_SCHEMA}"."{name}"'))  # nosec B608
    return len(tables)
