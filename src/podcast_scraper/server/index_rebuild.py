"""Background vector index rebuild coordination (GitHub #507 follow-up)."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Tuple

from fastapi import BackgroundTasks, FastAPI

logger = logging.getLogger(__name__)


class CorpusRebuildGate:
    """One mutex + status per resolved corpus path (in-memory; single-worker oriented)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = False
        self._last_error: str | None = None

    def try_begin(self) -> bool:
        """Return True if this call started a rebuild slot; False if already running."""
        with self._lock:
            if self._running:
                return False
            self._running = True
            self._last_error = None
            return True

    def end(self, error_message: str | None) -> None:
        """Mark rebuild finished and store the last error message (if any)."""
        with self._lock:
            self._running = False
            self._last_error = error_message

    def snapshot(self) -> Tuple[bool, str | None]:
        """Return ``(rebuild_in_progress, last_error)`` for stats polling."""
        with self._lock:
            return self._running, self._last_error


# Guards first-use creation of per-corpus gates. Without it two concurrent first-use callers (e.g. a
# rollback DELETE and a POST /api/index/rebuild for the same corpus) could each mint a DIFFERENT
# gate, both try_begin() succeed, and two rebuild=True runs hit one LanceDB dir — the double-rebuild
# the 409 exists to prevent (Fable-5 review finding #5).
_GATES_LOCK = threading.Lock()


def _gates_map(app: FastAPI) -> Dict[str, CorpusRebuildGate]:
    raw = getattr(app.state, "index_rebuild_gates", None)
    if raw is None:
        raw = {}
        app.state.index_rebuild_gates = raw
    return raw


def gate_for_corpus(app: FastAPI, corpus_resolved: Path) -> CorpusRebuildGate:
    """Return the mutex gate for a corpus path, creating it on first use (thread-safe)."""
    key = os.path.normpath(os.path.realpath(str(corpus_resolved)))
    with _GATES_LOCK:
        gates = _gates_map(app)
        if key not in gates:
            gates[key] = CorpusRebuildGate()
        return gates[key]


class NoJobQueue(RuntimeError):
    """This server runs no jobs queue, so a queued index job would never start."""


def require_job_queue(app: FastAPI) -> None:
    """Raise :class:`NoJobQueue` unless this server drains the jobs queue (``jobs_api``)."""
    if not getattr(app.state, "jobs_api_enabled", False):
        raise NoJobQueue("this server runs no jobs queue; index jobs are queued where it runs")


def queue_corpus_reindex(
    app: FastAPI, corpus_resolved: Path, *, rebuild: bool, background: BackgroundTasks
) -> Dict[str, Any]:
    """Queue a ``corpus_reindex`` job built with the corpus's own index settings, and ask the
    queue to start it when a slot is free (batch 5 P1: the build runs as its own process, not as
    a thread in the api). An identical queued job is returned instead of a second one."""
    from podcast_scraper.server.jobs import enqueue_reindex_job
    from podcast_scraper.server.operator_paths import viewer_operator_yaml_path

    require_job_queue(app)
    rec = enqueue_reindex_job(
        corpus_resolved,
        rebuild=rebuild,
        operator_yaml=viewer_operator_yaml_path(app, corpus_resolved),
    )
    background.add_task(_drain_unless_paused, app, corpus_resolved)
    return rec


async def _drain_unless_paused(app: FastAPI, corpus_resolved: Path) -> None:
    """The sweeper drains only the server's own corpus, every 30 s; this starts a job at once.
    ``drain_queue_async`` does not read the operator's pause flag, so it is read here. An api
    that cannot spawn (no job factory, no subprocess mode: an enqueue-only api) leaves the row
    to the api that can, rather than promote it into a spawn that fails."""
    from podcast_scraper.server.jobs import drain_queue_async, subprocess_exec_mode
    from podcast_scraper.server.queue_sweeper import drain_is_paused

    can_spawn = getattr(app.state, "jobs_subprocess_factory", None) is not None
    if not (can_spawn or subprocess_exec_mode()) or drain_is_paused(corpus_resolved):
        return
    try:
        await drain_queue_async(app, corpus_resolved)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("index job: drain after enqueue failed (%s); the sweeper retries", exc)


def _job_rows(corpus_resolved: Path) -> list[Dict[str, Any]]:
    """The corpus's job rows, or none when the registry cannot be read. A plain read, not the
    registry lock: the workbench polls stats, and a poll must not wait on a job's write."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper.db.engines import DatabaseNotReady
    from podcast_scraper.db.settings import NoCorpusDatabase
    from podcast_scraper.server.pipeline_job_registry import read_jobs

    try:
        return read_jobs(corpus_resolved)
    except (NoCorpusDatabase, DatabaseNotReady, SQLAlchemyError, OSError, ValueError) as exc:
        logger.warning("index stats: jobs unreadable (%s); reporting no job", exc)
        return []


def newest_reindex_job(corpus_resolved: Path) -> Dict[str, Any] | None:
    """The newest ``corpus_reindex`` row of the corpus's jobs, or None."""
    from podcast_scraper.server.jobs import COMMAND_REINDEX

    jobs = [j for j in _job_rows(corpus_resolved) if j.get("command_type") == COMMAND_REINDEX]
    return max(jobs, key=lambda j: str(j.get("created_at") or "")) if jobs else None


def job_writing_themes(corpus_resolved: Path) -> Dict[str, Any] | None:
    """A job that will write ``search/`` while a themes rebuild in the api would: any running
    job (a pipeline run re-derives the themes after its index), or a queued index job."""
    from podcast_scraper.server.jobs import COMMAND_REINDEX, STATUS_QUEUED, STATUS_RUNNING

    for job in _job_rows(corpus_resolved):
        status = job.get("status")
        if status == STATUS_RUNNING or (
            status == STATUS_QUEUED and job.get("command_type") == COMMAND_REINDEX
        ):
            return job
    return None


def rebuild_status_snapshot(app: FastAPI, corpus_resolved: Path) -> Tuple[bool, bool, str | None]:
    """Return ``(in_progress, queued, last_error)`` for index stats / UI polling: the newest
    index job's row, and the gate of a themes rebuild running in the api."""
    from podcast_scraper.server.jobs import STATUS_FAILED, STATUS_QUEUED, STATUS_RUNNING

    gate_running, gate_error = gate_for_corpus(app, corpus_resolved).snapshot()
    job = newest_reindex_job(corpus_resolved) or {}
    status = job.get("status")
    queued = status == STATUS_QUEUED
    in_progress = gate_running or queued or status == STATUS_RUNNING
    if status == STATUS_FAILED:
        return in_progress, queued, str(job.get("error_reason") or "index job failed")
    return in_progress, queued, gate_error
