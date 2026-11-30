"""An enrichment run's ``enrichment_runs`` row (database, 2026-11-30).

One row per run: ``natural_id`` is ``enrichment_run:{run_id}``, ``summary`` the run summary
unchanged (``enrichment.run_summary.build_run_summary``: the run's fields and ``per_enricher``),
``status`` its status (``ok``, ``partial``, ``failed``, ``cancelled``) and ``finished_at`` its end.
The executor writes it beside ``enrichments/run_summary.json``; served from rows, every reader of
that file reads the newest row instead (``enrichment.run_summary.read_run_summary``).

The conventions of ``ingestion_runs.record_run``: ``not_configured`` with no pipeline database URL;
a failure is logged and counted, and raised only with ``PODCAST_CORPUS_WRITE_STRICT`` set.
"""

from __future__ import annotations

import collections
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection

from podcast_scraper.db.corpus_writer import _strict, SyncFailed
from podcast_scraper.db.schema import enrichment_runs
from podcast_scraper.db.settings import pipeline_is_configured

logger = logging.getLogger(__name__)

#: This process's outcomes: ``written``, ``not_configured`` or ``failed``.
OUTCOMES: collections.Counter[str] = collections.Counter()


def run_natural_id(run_id: str) -> str:
    """``enrichment_run:{run_id}``."""
    return f"enrichment_run:{run_id}"


def _finished_at(summary: Mapping[str, Any]) -> Any:
    raw = summary.get("finished_at")
    try:
        found = datetime.fromisoformat(str(raw).replace("Z", "+00:00")) if raw else None
    except ValueError:
        found = None
    if found is None:
        return func.now()
    return found if found.tzinfo else found.replace(tzinfo=timezone.utc)


def record_run(summary: Mapping[str, Any]) -> str:
    """Upsert the run's row from its summary (``run_id``, ``status``, ``finished_at``). Returns
    and counts the outcome; never raises unless the strict setting is on."""
    if not pipeline_is_configured():
        return _count("not_configured")
    run_id = str(summary.get("run_id") or "")
    if not run_id:
        return _count("failed")
    natural_id = run_natural_id(run_id)
    try:
        from podcast_scraper.db.engines import pipeline_rw_engine

        values = _row_values(summary)
        stmt = insert(enrichment_runs).values(**values)
        with pipeline_rw_engine().begin() as conn:
            conn.execute(
                stmt.on_conflict_do_update(
                    index_elements=[enrichment_runs.c.natural_id],
                    set_={k: stmt.excluded[k] for k in values if k != "natural_id"},
                )
            )
    except Exception as exc:
        _count("failed")
        logger.warning("enrichment run row failed for %s: %s", natural_id, exc)
        if _strict():
            raise SyncFailed(f"enrichment run {natural_id}: {exc}") from exc
        return "failed"
    return _count("written")


def _row_values(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "natural_id": run_natural_id(str(summary["run_id"])),
        "status": str(summary.get("status") or "unknown"),
        "finished_at": _finished_at(summary),
        # Encoded as the file is (``default=str``), so a value JSON cannot encode does not fail
        # the run's last write.
        "summary": json.loads(json.dumps(dict(summary), default=str)),
    }


def import_run_summary(conn: Connection, corpus_root: Path) -> tuple[int, list[tuple[str, str]]]:
    """The corpus import's backfill: the last run's row from ``enrichments/run_summary.json`` (the
    only run the files keep), in the import's transaction. A run already written is left as it
    is. Returns the rows written (0 or 1) and the refusals: an unreadable file, or one naming no
    run."""
    from podcast_scraper.enrichment.paths import enrichment_run_summary_path

    path = enrichment_run_summary_path(Path(corpus_root))
    relpath = path.relative_to(Path(corpus_root)).as_posix()
    if not path.is_file():
        return 0, []
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return 0, [(relpath, f"not JSON: {exc}")]
    if not isinstance(summary, dict) or not str(summary.get("run_id") or ""):
        return 0, [(relpath, "names no run_id")]
    written = conn.execute(
        insert(enrichment_runs)
        .values(**_row_values(summary))
        .on_conflict_do_nothing(index_elements=[enrichment_runs.c.natural_id])
        .returning(enrichment_runs.c.enrichment_run_id)
    ).all()
    return len(written), []


def _count(outcome: str) -> str:
    OUTCOMES[outcome] += 1
    return outcome


def newest_summary() -> Optional[dict[str, Any]]:
    """Served from rows, the newest run's summary (``intents.newest_enrichment_run``), or None."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.intents import newest_enrichment_run

    with read_connection(corpus_ro_engine()) as conn:
        row = newest_enrichment_run(conn)
    summary = row["summary"] if row else None
    return summary if isinstance(summary, dict) else None
