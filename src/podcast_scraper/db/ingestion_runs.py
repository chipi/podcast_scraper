"""A pipeline run's ``ingestion_runs`` row (nf-w-public-run; database's verdicts, 2026-11-29).

One row per feed run: ``run_pipeline`` runs once per feed, and every feed of an API job shares the
job's ``--run-id``. ``natural_id`` is the run's key and the source's natural id joined by a colon;
the key is ``cfg.run_id``, else the run directory's name, since ``run.json``'s own ``run_id`` is a
time stamped at its end when none was given. ``source_id`` is the feed's ``sources`` row, NULL
while it has none (no episode of the feed was written yet, or a run with no feed).

``summary`` is the ``run.json`` body unchanged (manifest and metrics nested, the metric names
unchanged): corpus_metrics, the cost aggregation and the run histograms read them by name.
``status`` is ``running`` from the run's start; its end writes ``failed`` when the summary carries
a ``failure_summary`` or its metrics count an error, else ``succeeded``, and sets ``finished_at``.
``stale`` is the job reconcile's, for a run whose process died before its end.

The conventions of ``corpus_writer.sync_rows``: ``not_configured`` with no pipeline database URL;
a failure is logged and counted, and raised only with ``PODCAST_CORPUS_WRITE_STRICT`` set.
"""

from __future__ import annotations

import collections
import json
import logging
from typing import Any, Mapping, Optional, Sequence, Union

from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine

from podcast_scraper.db.corpus_keys import KeyNotDerivable, source_natural_id
from podcast_scraper.db.corpus_writer import _strict, SyncFailed
from podcast_scraper.db.schema import ingestion_runs, sources
from podcast_scraper.db.settings import pipeline_is_configured

logger = logging.getLogger(__name__)

RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
STALE = "stale"

#: This process's outcomes: ``written``, ``not_configured`` or ``failed``.
OUTCOMES: collections.Counter[str] = collections.Counter()


def run_source_natural_id(rss_url: Optional[str]) -> Optional[str]:
    """The run's source natural id: the one its episodes' metadata derives
    (``corpus_keys.source_natural_id`` of the feed id); ``None`` for a run with no feed."""
    if not rss_url:
        return None
    from podcast_scraper.workflow.metadata_generation import generate_feed_id

    try:
        return source_natural_id({"feed": {"feed_id": generate_feed_id(rss_url)}})
    except KeyNotDerivable:
        return None


def run_natural_id(run_key: str, source: Optional[str]) -> str:
    """``run_key:source``, or the key alone for a run with no source."""
    return f"{run_key}:{source}" if source else run_key


def summary_status(summary: Mapping[str, Any]) -> str:
    """``failed`` when the run's summary carries failures or its metrics count an error."""
    metrics = summary.get("metrics") or {}
    errors = metrics.get("errors_total") or 0
    return FAILED if summary.get("failure_summary") or errors else SUCCEEDED


def record_run(
    run_key: str,
    rss_url: Optional[str],
    *,
    status: str,
    summary: Optional[Mapping[str, Any]] = None,
) -> str:
    """Upsert the run's row: ``status`` and, when given, ``summary``; a status other than
    ``running`` sets ``finished_at``. Returns and counts the outcome; never raises unless the
    strict setting is on."""
    if not pipeline_is_configured():
        return _count("not_configured")
    source = run_source_natural_id(rss_url)
    natural_id = run_natural_id(run_key, source)
    try:
        from podcast_scraper.db.engines import pipeline_rw_engine

        with pipeline_rw_engine().begin() as conn:
            source_id = (
                conn.execute(
                    select(sources.c.source_id).where(sources.c.natural_id == source)
                ).scalar_one_or_none()
                if source
                else None
            )
            values: dict[str, Any] = {"natural_id": natural_id, "status": status}
            if source_id is not None:
                values["source_id"] = source_id
            if summary is not None:
                # Encoded as run.json is (``run_summary.save_run_summary``, ``default=str``): a
                # value JSON cannot encode would fail the end write and leave the row running.
                values["summary"] = json.loads(json.dumps(summary, default=str))
            if status != RUNNING:
                values["finished_at"] = func.now()
            stmt = insert(ingestion_runs).values(**values)
            conn.execute(
                stmt.on_conflict_do_update(
                    index_elements=[ingestion_runs.c.natural_id],
                    set_={k: stmt.excluded[k] for k in values if k != "natural_id"},
                )
            )
    except Exception as exc:
        _count("failed")
        logger.warning("ingestion run row failed for %s: %s", natural_id, exc)
        if _strict():
            raise SyncFailed(f"ingestion run {natural_id}: {exc}") from exc
        return "failed"
    return _count("written")


def _count(outcome: str) -> str:
    OUTCOMES[outcome] += 1
    return outcome


def mark_job_runs_stale(db: Union[Connection, Engine], job_ids: Sequence[str]) -> int:
    """Close the ``running`` runs of the given jobs as ``stale``: the job reconcile found their
    process dead (or past the wall clock), so none is left to write the run's end. A run's
    ``natural_id`` begins ``<job_id>:`` (the job's run id, then the feed's source). Pass the
    job-store's connection to do it in the transaction that marks the job; an engine opens its
    own. Returns the number of runs closed."""
    ids = [j for j in job_ids if j]
    if not ids:
        return 0
    match = or_(
        *[
            or_(
                ingestion_runs.c.natural_id == job_id,
                ingestion_runs.c.natural_id.startswith(f"{job_id}:", autoescape=True),
            )
            for job_id in ids
        ]
    )
    stmt = (
        update(ingestion_runs)
        .where(ingestion_runs.c.status == RUNNING, match)
        .values(status=STALE, finished_at=func.now())
    )
    if isinstance(db, Engine):
        with db.begin() as conn:
            return conn.execute(stmt).rowcount
    return db.execute(stmt).rowcount
