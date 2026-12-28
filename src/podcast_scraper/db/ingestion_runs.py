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
A run that raises before its end closes a still ``running`` row ``failed``
(:func:`fail_running_run`).
``stale`` is the job reconcile's, for a run whose process died before its end.

The conventions of ``corpus_writer.sync_rows``: ``not_configured`` with no pipeline database URL;
a failure is logged and counted, and raised only with ``PODCAST_CORPUS_WRITE_STRICT`` set.
"""

from __future__ import annotations

import collections
import json
import logging
from pathlib import Path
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
                    # A data job's row (``job_kind`` set) is never overwritten by a pipeline run.
                    where=ingestion_runs.c.job_kind.is_(None),
                )
            )
    except Exception as exc:
        _count("failed")
        logger.warning("ingestion run row failed for %s: %s", natural_id, exc)
        if _strict():
            raise SyncFailed(f"ingestion run {natural_id}: {exc}") from exc
        return "failed"
    return _count("written")


def fail_running_run(run_key: str, rss_url: Optional[str]) -> str:
    """Close the run's row ``failed`` if it is still ``running``: the run raised (an error, or a
    cancel's SIGINT unwinding through it) before its end wrote a status (batch 5: g95's run 9587,
    a nightly cancelled with exit 130, stayed ``running`` 18 days). An end already written, or a
    data job's row, is left as it is (``unchanged``). Counted and never raised, as
    :func:`record_run`, also with the strict setting: the run's own error is the one to see."""
    if not pipeline_is_configured():
        return _count("not_configured")
    natural_id = run_natural_id(run_key, run_source_natural_id(rss_url))
    try:
        from podcast_scraper.db.engines import pipeline_rw_engine

        with pipeline_rw_engine().begin() as conn:
            closed = conn.execute(
                update(ingestion_runs)
                .where(
                    ingestion_runs.c.natural_id == natural_id,
                    ingestion_runs.c.status == RUNNING,
                    ingestion_runs.c.job_kind.is_(None),
                )
                .values(status=FAILED, finished_at=func.now())
            ).rowcount
    except Exception as exc:
        _count("failed")
        logger.warning("ingestion run row not closed for %s: %s", natural_id, exc)
        return "failed"
    return _count("written" if closed else "unchanged")


def _count(outcome: str) -> str:
    OUTCOMES[outcome] += 1
    return outcome


def mark_job_runs_stale(db: Union[Connection, Engine], job_ids: Sequence[str]) -> int:
    """Close the ``running`` runs of the given jobs as ``stale``: the job reconcile found their
    process dead (or past the wall clock), so none is left to write the run's end. A run's
    ``natural_id`` begins ``<job_id>:`` (the job's run id, then the feed's source). Pass the
    job-store's connection to do it in the transaction that marks the job; an engine opens its
    own. A data job's rows (``job_kind`` set, ``db.job_runs``) are left alone. Returns the number
    of runs closed."""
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
        .where(ingestion_runs.c.status == RUNNING, ingestion_runs.c.job_kind.is_(None), match)
        .values(status=STALE, finished_at=func.now())
    )
    if isinstance(db, Engine):
        with db.begin() as conn:
            return conn.execute(stmt).rowcount
    return db.execute(stmt).rowcount


def backfill_run_key(run_dir_name: str, summary: Mapping[str, Any]) -> str:
    """The run key the pipeline gave a run, read back from its directory: its ``--run-id`` when
    one was given (the directory's name carries it, ``run_<id>_<time>``), else the directory's
    name (``orchestration._run_key``; ``run.json``'s own ``run_id`` is then a time stamped at its
    end)."""
    run_id = summary.get("run_id")
    if isinstance(run_id, str) and run_id.strip() and run_id.strip() in run_dir_name:
        return run_id.strip()
    return run_dir_name


def _run_dir_source(run_dir: Path) -> Optional[str]:
    """The run's source natural id from its first readable metadata file (the feed id the
    pipeline derives from the feed URL, as :func:`run_source_natural_id` does)."""
    for path in sorted((run_dir / "metadata").glob("*.metadata.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            return source_natural_id(doc)
        except (OSError, ValueError, KeyNotDerivable):
            continue
    return None


def _feed_dir_source(feed_dir: Path) -> Optional[str]:
    """The source of every run under one feed folder (``feeds/<feed>/``): the first of its runs'
    metadata that names one. A run that wrote no episode has no metadata of its own (7,251 of
    8,722 runs on snapshot-prod-20261129); keyed without a source, one API job's ``--run-id``
    shared by many feeds made 258 runs collide on one natural id."""
    return next(
        (s for s in (_run_dir_source(r) for r in sorted(feed_dir.glob("run_*"))) if s), None
    )


def import_runs(conn: Connection, corpus_root: Path) -> tuple[int, list[tuple[str, str]]]:
    """The corpus import's backfill of ``ingestion_runs`` from every ``run.json`` (database,
    2026-11-30): the row :func:`record_run` writes at a run's end, in the import's transaction.
    A run already written is left as it is, so a second import writes nothing. Returns the rows
    written and the skipped files (unreadable, not a JSON object, or a run whose key another run
    with a different summary already holds: listed with that key, never dropped silently)."""
    root = Path(corpus_root)
    sources_by_natural: dict[str, int] = {}
    source_of_feed: dict[Path, Optional[str]] = {}
    written = 0
    skipped: list[tuple[str, str]] = []
    for path in sorted(root.glob("feeds/*/run_*/run.json")):
        relpath = path.relative_to(root).as_posix()
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            skipped.append((relpath, f"run.json unreadable: {exc}"))
            continue
        if not isinstance(summary, dict):
            skipped.append((relpath, "run.json is not a JSON object"))
            continue
        feed_dir = path.parent.parent
        if feed_dir not in source_of_feed:
            source_of_feed[feed_dir] = _feed_dir_source(feed_dir)
        source = source_of_feed[feed_dir]
        if source is not None and source not in sources_by_natural:
            found = conn.execute(
                select(sources.c.source_id).where(sources.c.natural_id == source)
            ).scalar_one_or_none()
            if found is not None:
                sources_by_natural[source] = found
        values: dict[str, Any] = {
            "natural_id": run_natural_id(backfill_run_key(path.parent.name, summary), source),
            "status": summary_status(summary),
            "summary": json.loads(json.dumps(summary, default=str)),
            "finished_at": _stamped(summary.get("created_at")),
        }
        if source is not None and source in sources_by_natural:
            values["source_id"] = sources_by_natural[source]
        inserted = conn.execute(
            insert(ingestion_runs)
            .values(**values)
            .on_conflict_do_nothing(index_elements=[ingestion_runs.c.natural_id])
            .returning(ingestion_runs.c.natural_id)
        ).all()
        if inserted:
            written += 1
            continue
        held = conn.execute(
            select(ingestion_runs.c.summary).where(
                ingestion_runs.c.natural_id == values["natural_id"]
            )
        ).scalar_one()
        if held != values["summary"]:
            skipped.append(
                (relpath, f"run {values['natural_id']} is already written by another run")
            )
    return written, skipped


def _stamped(raw: Any) -> Any:
    """``run.json``'s ``created_at`` (stamped at the run's end) as its end, else now."""
    from datetime import datetime, timezone

    try:
        found = datetime.fromisoformat(str(raw).replace("Z", "+00:00")) if raw else None
    except ValueError:
        found = None
    if found is None:
        return func.now()
    return found if found.tzinfo else found.replace(tzinfo=timezone.utc)
