"""The ``database`` component of the health contract (plan row 37, the database session's spec).

Every 10 s a background check runs ``SELECT 1`` on the plane's ro engine and on the ``corpus_ro``
engine, each under a 2 s statement timeout, and reads on the same connections what makes the
database degraded:

* a ``SELECT 1`` slower than :data:`SLOW_MS`;
* connections at :data:`CONNECTIONS_DEGRADED` of ``max_connections`` or more;
* a schema whose applied revision is not the code's head (``alembic_version`` read with a plain
  SELECT: alembic's ``MigrationContext`` logs two INFO lines each time it is configured);
* an exclusive ``corpus`` lease in ``job_leases``, its holder named in the reason.

The plane's revision it reads is what ``/api/version`` and ``podcast_db_schema_info`` serve
(:func:`schema_state`), so neither reads the database per call or per scrape.
"""

from __future__ import annotations

import functools
import time
from typing import Any

from sqlalchemy import column, Connection, Engine, select, table, text

from podcast_scraper.health_contract import (
    ComponentProbe,
    DEGRADED,
    Reading,
    register_component,
    unregister_component,
    UP,
)

INTERVAL_S = 10.0
STATEMENT_TIMEOUT_MS = 2000
SLOW_MS = 500
CONNECTIONS_DEGRADED = 0.7
COMPONENT = "database"


@functools.lru_cache(maxsize=None)
def _head(schema: str) -> str:
    from podcast_scraper.db import migrate

    return migrate.head_revision(schema)


def applied_revision(conn: Connection, schema: str) -> str | None:
    """The default history's applied revision in ``schema``, by a plain SELECT; ``None`` when the
    schema was never upgraded."""
    from podcast_scraper.db import migrate

    hist = migrate.KERNEL if schema != migrate.CORPUS_SCHEMA else migrate.CORPUS
    quoting = conn.dialect.identifier_preparer
    name = f"{quoting.quote_schema(schema)}.{quoting.quote(hist.version_table)}"
    if conn.execute(text("SELECT to_regclass(:name)"), {"name": name}).scalar() is None:
        return None
    versions = table(hist.version_table, column("version_num"), schema=schema)
    rows = conn.execute(select(versions.c.version_num)).scalars().all()
    return rows[0] if len(rows) == 1 else (",".join(sorted(rows)) or None)


def schema_state(conn: Connection, plane: str) -> dict[str, Any]:
    """The plane's revision block ``/api/version`` serves: current, head, server version."""
    current = applied_revision(conn, plane)
    head = _head(plane)
    return {
        "current_revision": current,
        "head_revision": head,
        "server_version": conn.execute(text("SHOW server_version")).scalar(),
        "schema_at_head": current == head,
    }


def _targets() -> list[tuple[str, Engine, str]]:
    from podcast_scraper.db import engines
    from podcast_scraper.db.schema import CORPUS_SCHEMA
    from podcast_scraper.db.settings import corpus_is_configured

    out: list[tuple[str, Engine, str]] = []
    settings = engines.current_settings() if engines.engines_open() else None
    if settings is not None:
        out.append(("plane", engines.ro_engine(), settings.plane))
    if corpus_is_configured():
        out.append(("corpus", engines.corpus_ro_engine(), CORPUS_SCHEMA))
    return out


def _check_one(label: str, engine: Engine, schema: str, reasons: list[str]) -> tuple[int, dict]:
    from podcast_scraper.db.schema import CORPUS_SCHEMA

    with engine.connect() as conn, conn.begin():
        conn.execute(text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"))
        started = time.perf_counter()
        conn.execute(text("SELECT 1"))
        latency_ms = int((time.perf_counter() - started) * 1000)
        if latency_ms > SLOW_MS:
            reasons.append(f"{label} answered SELECT 1 in {latency_ms} ms")
        used, limit = conn.execute(
            text(
                "SELECT (SELECT count(*) FROM pg_stat_activity"
                " WHERE backend_type = 'client backend'),"
                " current_setting('max_connections')::int"
            )
        ).one()
        if limit and used >= CONNECTIONS_DEGRADED * limit:
            reasons.append(f"{label}: {used} of {limit} connections in use")
        detail: dict[str, Any] = {}
        if schema == CORPUS_SCHEMA:
            current = applied_revision(conn, schema)
            if current != _head(schema):
                reasons.append(f"corpus schema at {current}, the code's head is {_head(schema)}")
            holders = _corpus_lease_holders(conn)
            if holders is None:
                reasons.append("the corpus leases could not be read")
            elif holders:
                reasons.append(f"corpus exclusive lease held by {', '.join(sorted(holders))}")
        else:
            detail = {"plane": schema, **schema_state(conn, schema)}
            if not detail["schema_at_head"]:
                reasons.append(
                    f"{schema} schema at {detail['current_revision']},"
                    f" the code's head is {detail['head_revision']}"
                )
    return latency_ms, detail


def _corpus_lease_holders(conn: Connection) -> list[str] | None:
    """Holders of a live exclusive ``corpus`` lease; ``None`` when the leases cannot be read (a
    role without the grant), in a savepoint so the rest of the check still stands."""
    from sqlalchemy.exc import DBAPIError

    from podcast_scraper.db.schema import job_leases

    try:
        with conn.begin_nested():
            return list(
                conn.execute(
                    select(job_leases.c.holder).where(
                        job_leases.c.resource == "corpus",
                        job_leases.c.mode == "exclusive",
                        job_leases.c.expires_at > text("now()"),
                    )
                ).scalars()
            )
    except DBAPIError:
        return None


def check_database() -> Reading:
    """One check of every database this process uses; raises when one cannot be read."""
    reasons: list[str] = []
    latencies: list[int] = []
    detail: dict[str, Any] = {}
    for label, engine, schema in _targets():
        latency_ms, found = _check_one(label, engine, schema, reasons)
        latencies.append(latency_ms)
        detail.update(found)
    return Reading(
        status=DEGRADED if reasons else UP,
        reason="; ".join(reasons) or None,
        latency_ms=max(latencies) if latencies else None,
        detail=detail,
    )


def install_database_component() -> ComponentProbe | None:
    """Register the ``database`` component when this process uses a database; the api, the
    pipeline and the surfaces all call this. Returns the probe, or ``None`` with no database."""
    from podcast_scraper.db import engines
    from podcast_scraper.db.settings import corpus_is_configured

    if not (engines.engines_open() or corpus_is_configured()):
        unregister_component(COMPONENT)  # an earlier app's, in this process
        return None
    probe = ComponentProbe(
        COMPONENT, "database", check_database, interval_s=INTERVAL_S, timeout_s=5.0
    )
    register_component(probe, needed_by=("api", "search"))
    return probe


def latest_schema_state() -> dict[str, Any] | None:
    """The plane's revision block from the probe's last check, or ``None`` before one."""
    from podcast_scraper.health_contract import component

    probe = component(COMPONENT)
    reading = probe.last_reading if probe is not None else None
    if reading is None or "current_revision" not in reading.detail:
        return None
    return dict(reading.detail)


__all__ = [
    "applied_revision",
    "check_database",
    "install_database_component",
    "latest_schema_state",
    "schema_state",
]
