"""Row writers beside five operations files (batch 3 item 38; database, 2026-12-11): writers only.

Each file writer keeps writing its file; beside it, one function here writes the same fact to its
table: ``corpus_incidents`` (``corpus_incidents.jsonl``), ``run_item_outcomes`` (the run index's
status map, a language refusal), ``processing_stages`` (the episode manifest's stage blocks),
``parked_items`` (``parked_episodes.json``) and ``source_events`` (``show_events/*.jsonl``). Nothing
reads the rows yet, and nothing backfills them.

The conventions of :func:`podcast_scraper.db.ingestion_runs.record_run`: ``not_configured`` with no
pipeline database URL; a failure is logged and counted, and raised only with
``PODCAST_CORPUS_WRITE_STRICT`` set. Each function returns its outcome, counted in
:data:`OUTCOMES` under its table's name.

A run is named by its **run key**, the string ``record_run`` receives (``--run-id``, else the run
directory's name), and the feed's URL: :func:`resolve_run_id` builds the run's natural id from the
two as ``record_run`` does. A run it does not find leaves ``run_id`` NULL where the column allows
it, so a row is not lost for a run row that was never written.
"""

from __future__ import annotations

import collections
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection

from podcast_scraper.db.corpus_writer import item_id_for
from podcast_scraper.db.ingestion_runs import run_natural_id, run_source_natural_id
from podcast_scraper.db.schema import (
    corpus_incidents,
    ingestion_runs,
    parked_items,
    processing_stages,
    run_item_outcomes,
    source_events,
    sources,
)
from podcast_scraper.db.settings import pipeline_is_configured

logger = logging.getLogger(__name__)

#: This process's outcomes by table: ``written``, ``not_configured``, ``failed`` and the table's
#: own refusals (``no_run``, ``no_source``, ``no_episode``, ``not_found``).
OUTCOMES: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)


def _count(table: str, outcome: str) -> str:
    OUTCOMES[table][outcome] += 1
    return outcome


def _write(table: str, label: str, body: Callable[[Connection], str]) -> str:
    """Run ``body`` in one pipeline transaction; it returns the outcome (``written``, or a refusal
    that wrote nothing). Never raises, even under the strict setting: these writers run beside a
    file that is still written, often inside an error handler, and no reader uses their rows yet."""
    if not pipeline_is_configured():
        return _count(table, "not_configured")
    try:
        from podcast_scraper.db.engines import pipeline_rw_engine

        with pipeline_rw_engine().begin() as conn:
            outcome = body(conn)
    except Exception as exc:  # noqa: BLE001 - a row failure must not replace what is recorded
        # Becomes strict in item 46, when the readers move to these rows. Until then a raise here
        # would end a run that was only recording a failure, and prod sets the strict setting.
        _count(table, "failed")
        logger.error("%s row not written for %s: %s: %s", table, label, type(exc).__name__, exc)
        return "failed"
    return _count(table, outcome)


def resolve_run_id(
    conn: Connection, run_key: Optional[str], rss_url: Optional[str] = None
) -> Optional[int]:
    """``ingestion_runs.run_id`` of the run ``record_run(run_key, rss_url)`` wrote, or ``None``.

    With the feed URL the natural id is exact. Without it a key one run holds is found by its
    key (``<key>`` or ``<key>:<source>``); a key several feeds' runs share is not guessed."""
    if not run_key:
        return None
    natural_id = run_natural_id(run_key, run_source_natural_id(rss_url))
    found = conn.execute(
        select(ingestion_runs.c.run_id).where(ingestion_runs.c.natural_id == natural_id)
    ).scalar_one_or_none()
    if found is not None or rss_url:
        return found
    held = conn.execute(
        select(ingestion_runs.c.run_id).where(
            ingestion_runs.c.natural_id.startswith(f"{run_key}:", autoescape=True)
        )
    ).all()
    return held[0][0] if len(held) == 1 else None


def _moment(raw: Any) -> Any:
    """An ISO time as a datetime (UTC when it states no offset), else now."""
    try:
        found = datetime.fromisoformat(str(raw).replace("Z", "+00:00")) if raw else None
    except ValueError:
        found = None
    if found is None:
        return func.now()
    return found if found.tzinfo else found.replace(tzinfo=timezone.utc)


def record_incident(record: Mapping[str, Any], *, run_key: Optional[str] = None) -> str:
    """One ``corpus_incidents`` row of an incident, ``record`` being the JSONL line (its
    ``episode_idx`` has no column). The feed's URL names the run with ``run_key``."""
    label = str(record.get("episode_id") or record.get("feed_url") or record.get("scope"))

    def body(conn: Connection) -> str:
        conn.execute(
            insert(corpus_incidents).values(
                run_id=resolve_run_id(conn, run_key, record.get("feed_url")),
                scope=record.get("scope"),
                category=record.get("category"),
                stage=record.get("stage"),
                exception_type=record.get("exception_type"),
                message=record.get("message"),
                feed_url=record.get("feed_url"),
                episode_id=record.get("episode_id"),
            )
        )
        return "written"

    return _write("corpus_incidents", label, body)


def _outcome_values(
    conn: Connection, run_id: int, episode_id: str, outcome: str, detail: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "item_id": item_id_for(conn, episode_id),
        "outcome": outcome,
        "detail": {"episode_id": episode_id, **detail},
    }


def record_run_outcomes(
    run_key: Optional[str], rss_url: Optional[str], statuses: Mapping[str, Mapping[str, Any]]
) -> str:
    """A run's ``run_item_outcomes``: one row per episode of ``statuses`` (the run index's status
    map: episode id to ``status``, ``error_type``, ``error_message``, ``stage``), the outcome its
    status. ``no_run`` (nothing written) when the run has no row: ``run_id`` is not nullable."""

    def body(conn: Connection) -> str:
        run_id = resolve_run_id(conn, run_key, rss_url)
        if run_id is None:
            return "no_run"
        values = [
            _outcome_values(
                conn,
                run_id,
                episode_id,
                str(info.get("status") or "ok"),
                {k: v for k, v in info.items() if k != "status"},
            )
            for episode_id, info in statuses.items()
        ]
        if values:
            conn.execute(insert(run_item_outcomes), values)
        return "written"

    return _write("run_item_outcomes", str(run_key), body)


def record_run_item_outcome(
    run_key: Optional[str],
    rss_url: Optional[str],
    episode_id: str,
    outcome: str,
    detail: Optional[Mapping[str, Any]] = None,
) -> str:
    """One ``run_item_outcomes`` row (a language refusal: outcome ``language_refused``); the
    episode id rides in ``detail``."""

    def body(conn: Connection) -> str:
        run_id = resolve_run_id(conn, run_key, rss_url)
        if run_id is None:
            return "no_run"
        conn.execute(
            insert(run_item_outcomes).values(
                **_outcome_values(conn, run_id, episode_id, outcome, detail or {})
            )
        )
        return "written"

    return _write("run_item_outcomes", episode_id, body)


def record_stage(
    episode_id: Optional[str],
    stage: str,
    block: Mapping[str, Any],
    *,
    run_key: Optional[str],
    rss_url: Optional[str],
    git_sha: Optional[str] = None,
) -> str:
    """The episode's ``processing_stages`` row for ``stage``: its status and ``block`` (the
    manifest's stage block, with the episode id) as ``detail``. One row per (run, item, stage): a
    second call updates it. The item's row may not exist yet when its stages are written (its
    metadata sync comes after), so ``item_id`` is NULL until a later call finds it, and the row is
    then matched by the episode id in ``detail``."""

    def body(conn: Connection) -> str:
        if not episode_id:
            return "no_episode"
        run_id = resolve_run_id(conn, run_key, rss_url)
        item_id = item_id_for(conn, episode_id)
        status = block.get("status") or ("ok" if block.get("ran") else "skipped")
        values = {
            "stage": stage,
            "method_version": block.get("method_version"),
            "model": block.get("model"),
            "git_sha": git_sha,
            "run_id": run_id,
            "item_id": item_id,
            "status": status,
            "detail": {**block, "episode_id": episode_id},
        }
        by_episode = and_(
            processing_stages.c.item_id.is_(None),
            processing_stages.c.detail["episode_id"].astext == episode_id,
        )
        held = conn.execute(
            select(processing_stages.c.processing_stage_id)
            .where(
                processing_stages.c.stage == stage,
                processing_stages.c.run_id.is_not_distinct_from(run_id),
                (
                    or_(processing_stages.c.item_id == item_id, by_episode)
                    if item_id is not None
                    else by_episode
                ),
            )
            .order_by(processing_stages.c.processing_stage_id)
            .limit(1)
        ).scalar_one_or_none()
        if held is None:
            conn.execute(insert(processing_stages).values(**values))
        else:
            conn.execute(
                update(processing_stages)
                .where(processing_stages.c.processing_stage_id == held)
                .values(**values)
            )
        return "written"

    return _write("processing_stages", f"{episode_id}/{stage}", body)


def record_parked(
    park_key: str,
    *,
    feed_url: Optional[str],
    stage: Optional[str],
    failures: Sequence[Mapping[str, Any]],
    parked_at: Any,
) -> str:
    """The ``parked_items`` row of a parked item, keyed by ``park_key``: parking it again (after a
    release) overwrites the row and clears ``released_at``."""

    def body(conn: Connection) -> str:
        values = {
            "feed_url": feed_url,
            "stage": stage,
            "failures": [dict(f) for f in failures],
            "parked_at": _moment(parked_at),
            "released_at": None,
        }
        stmt = insert(parked_items).values(park_key=park_key, **values)
        conn.execute(
            stmt.on_conflict_do_update(index_elements=[parked_items.c.park_key], set_=values)
        )
        return "written"

    return _write("parked_items", park_key, body)


def record_released(park_keys: Sequence[str]) -> str:
    """Set ``released_at`` on the parked items' rows; ``not_found`` when none has a row (parked
    before the rows were written: nothing backfills them)."""
    keys = list(park_keys)

    def body(conn: Connection) -> str:
        done = conn.execute(
            update(parked_items)
            .where(parked_items.c.park_key.in_(keys))
            .values(released_at=func.now())
        ).rowcount
        return "written" if done else "not_found"

    return _write("parked_items", ", ".join(keys), body)


def record_source_event(
    event: Mapping[str, Any], *, run_key: Optional[str], rss_url: Optional[str]
) -> str:
    """One ``source_events`` row: ``event`` (the JSONL line) of the show ``rss_url`` names.
    ``no_source`` (nothing written) when the feed has no ``sources`` row: ``source_id`` is not
    nullable."""

    def body(conn: Connection) -> str:
        natural_id = run_source_natural_id(rss_url)
        source_id = (
            conn.execute(
                select(sources.c.source_id).where(sources.c.natural_id == natural_id)
            ).scalar_one_or_none()
            if natural_id
            else None
        )
        if source_id is None:
            return "no_source"
        conn.execute(
            insert(source_events).values(
                source_id=source_id,
                run_id=resolve_run_id(conn, run_key, rss_url),
                event=dict(event),
            )
        )
        return "written"

    return _write("source_events", str(event.get("event_type")), body)
