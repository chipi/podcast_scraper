"""The rows of five operations files (batch 3 items 38 and 46): their writers and their readers.

Each file writer keeps writing its file; beside it, one function here writes the same fact to its
table: ``corpus_incidents`` (``corpus_incidents.jsonl``), ``run_item_outcomes`` (the run index's
status map, a language refusal), ``processing_stages`` and ``processing_manifests`` (the episode
manifest), ``parked_items`` (``parked_episodes.json``) and ``source_events``
(``show_events/*.jsonl``). With a pipeline database configured, the readers read these rows
(item 46); without one they read the files, which are still written. Migration 0079 imports the
files written before the rows were.

The conventions of :func:`podcast_scraper.db.ingestion_runs.record_run`: ``not_configured`` with no
pipeline database URL; a failure is logged and counted, and raised with
``PODCAST_CORPUS_WRITE_STRICT`` set, which prod sets: a reader of these rows would otherwise miss
what was never written. Each function returns its outcome, counted in :data:`OUTCOMES` under its
table's name.

A run is named by its **run key**, the string ``record_run`` receives (``--run-id``, else the run
directory's name), and the feed's URL: :func:`resolve_run_id` builds the run's natural id from the
two as ``record_run`` does. A run it does not find leaves ``run_id`` NULL where the column allows
it, so a row is not lost for a run row that was never written.
"""

from __future__ import annotations

import collections
import copy
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Mapping, Optional, TypeVar

from sqlalchemy import and_, delete, false, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection

from podcast_scraper.db.corpus_writer import _strict, item_id_for
from podcast_scraper.db.ingestion_runs import run_natural_id, run_source_natural_id
from podcast_scraper.db.schema import (
    content_items,
    corpus_incidents,
    ingestion_runs,
    parked_items,
    processing_manifests,
    processing_stages,
    run_item_outcomes,
    source_events,
    sources,
)
from podcast_scraper.db.settings import pipeline_is_configured
from podcast_scraper.utils.reason_text import cap_reason

logger = logging.getLogger(__name__)

#: This process's outcomes by table: ``written``, ``not_configured``, ``failed`` and the table's
#: own refusals (``no_run``, ``no_source``, ``no_episode``, ``not_found``).
OUTCOMES: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)


def _count(table: str, outcome: str) -> str:
    OUTCOMES[table][outcome] += 1
    return outcome


T = TypeVar("T")


def _transact(
    table: str, label: str, body: Callable[[Connection], T], failed: T, *, may_raise: bool = True
) -> T:
    """Run ``body`` in one pipeline transaction and return what it returns. A failure is counted
    and logged, then raised under the strict setting (item 46: the readers read these rows, so a
    row not written is state lost) unless ``may_raise`` is false, else ``failed`` is returned."""
    try:
        from podcast_scraper.db.engines import pipeline_rw_engine

        with pipeline_rw_engine().begin() as conn:
            return body(conn)
    except Exception as exc:
        _count(table, "failed")
        logger.error("%s row not written for %s: %s: %s", table, label, type(exc).__name__, exc)
        if may_raise and _strict():
            raise
        return failed


def _write(
    table: str, label: str, body: Callable[[Connection], str], *, may_raise: bool = True
) -> str:
    """Run ``body`` in one pipeline transaction; it returns the outcome (``written``, or a refusal
    that wrote nothing). ``failed`` when it fails, raised under the strict setting unless
    ``may_raise`` is false."""
    if not pipeline_is_configured():
        return _count(table, "not_configured")
    outcome = _transact(table, label, body, "failed", may_raise=may_raise)
    # A failure is counted where it is caught.
    return outcome if outcome == "failed" else _count(table, outcome)


def _read(body: Callable[[Connection], T], conn: Optional[Connection] = None) -> T:
    """``body`` on ``conn`` when given (a migration's transaction, which reads its own writes),
    else on a read connection of the pipeline database."""
    if conn is not None:
        return body(conn)
    from podcast_scraper.db.engines import pipeline_rw_engine, read_connection

    with read_connection(pipeline_rw_engine()) as read:
        return body(read)


def _iso(moment: Optional[datetime]) -> Optional[str]:
    """A stored time as the files write it: UTC, whole seconds, ``Z``."""
    if moment is None:
        return None
    utc = moment.astimezone(timezone.utc).replace(microsecond=0)
    return utc.isoformat().replace("+00:00", "Z")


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
            ingestion_runs.c.natural_id.startswith(f"{run_key}:", autoescape=True),
            ingestion_runs.c.job_kind.is_(None),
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


def record_incident(
    record: Mapping[str, Any], *, run_key: Optional[str] = None, may_raise: bool = True
) -> str:
    """One ``corpus_incidents`` row of an incident, ``record`` being the JSONL line. The feed's
    URL names the run with ``run_key``. ``may_raise`` false: a failed row is logged, never raised,
    for a batch recording one feed's failure, which must go on to the next feed. A failed row's
    log names the feed and the incident's kind, so the incident is not lost from the log either
    (batch 3 item 46)."""
    where = " ".join(
        str(record[k]) for k in ("feed_url", "episode_id") if record.get(k) not in (None, "")
    )
    kind = ", ".join(str(record.get(k) or "-") for k in ("scope", "category", "stage"))
    label = f"{where or '-'} ({kind})"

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
                episode_idx=_episode_idx(record.get("episode_idx")),
            )
        )
        return "written"

    return _write("corpus_incidents", label, body, may_raise=may_raise)


def _episode_idx(raw: Any) -> Optional[int]:
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


#: An incident row's fields, as the JSONL line names them.
_INCIDENT_FIELDS = (
    "scope",
    "category",
    "stage",
    "exception_type",
    "message",
    "feed_url",
    "episode_id",
    "episode_idx",
)


def incident_high_water() -> Optional[int]:
    """The newest ``corpus_incidents`` row's id (0 with none): a batch's incidents are the rows
    after the mark it took at its start. ``None`` with no pipeline database."""
    if not pipeline_is_configured():
        return None
    return _read(
        lambda conn: int(
            conn.execute(select(func.max(corpus_incidents.c.incident_id))).scalar() or 0
        )
    )


def incidents_after(high_water: int) -> list[dict[str, Any]]:
    """The incidents written after ``high_water`` (:func:`incident_high_water`), oldest first, each
    as its JSONL line's fields."""
    cols = [corpus_incidents.c[name] for name in _INCIDENT_FIELDS]
    rows = _read(
        lambda conn: conn.execute(
            select(*cols)
            .where(corpus_incidents.c.incident_id > high_water)
            .order_by(corpus_incidents.c.incident_id)
        ).all()
    )
    return [dict(row._mapping) for row in rows]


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
    metadata sync comes after), so ``item_id`` is NULL until the sync that creates the row fills
    it (``corpus_writer.claim_earlier_stages``) or a later call finds it; until then the row is
    matched by the episode id in ``detail``."""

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


#: A park entry as ``parked_episodes.json`` holds it: ``feed_url``, ``failures``, ``parked_at``.
ParkEntries = Dict[str, Dict[str, Any]]


def _open_park_entries(conn: Connection, *, lock: bool = False) -> ParkEntries:
    stmt = select(
        parked_items.c.park_key,
        parked_items.c.feed_url,
        parked_items.c.failures,
        parked_items.c.parked_at,
    ).where(parked_items.c.released_at.is_(None))
    if lock:
        stmt = stmt.with_for_update()
    return {
        row.park_key: {
            "feed_url": row.feed_url,
            "failures": list(row.failures or []),
            "parked_at": _iso(row.parked_at),
        }
        for row in conn.execute(stmt.order_by(parked_items.c.park_key))
    }


def park_entries(*, conn: Optional[Connection] = None) -> ParkEntries:
    """The items parked or counting failures (not released), as the state file holds them."""
    return _read(_open_park_entries, conn)


def _park_stage(entry: Mapping[str, Any]) -> str:
    failures = entry.get("failures") or []
    return str((failures[-1] if failures else {}).get("stage") or "transcription")


def apply_park_state(
    mutate: Callable[[ParkEntries], T], *, label: str = "park state"
) -> Optional[T]:
    """Change the park state as the state file is changed, in one transaction: the open rows are
    locked and read, ``mutate`` changes them (as it would the file's ``episodes``) and returns its
    result, and the difference is written. A new or changed entry is upserted (a re-park clears
    ``released_at``); a removed counting entry is deleted (a pass cleared it); a removed parked
    entry is released (``released_at``, so the row keeps its history). ``None`` with no pipeline
    database, or when the change failed (raised under the strict setting)."""
    if not pipeline_is_configured():
        _count("parked_items", "not_configured")
        return None

    def body(conn: Connection) -> Optional[T]:
        before = _open_park_entries(conn, lock=True)
        after = copy.deepcopy(before)
        result = mutate(after)
        for key in sorted(before.keys() - after.keys()):
            held = parked_items.c.park_key == key
            if before[key]["parked_at"]:
                conn.execute(update(parked_items).where(held).values(released_at=func.now()))
            else:
                conn.execute(delete(parked_items).where(held))
        for key, entry in sorted(after.items()):
            if before.get(key) == entry:
                continue
            parked_at = entry.get("parked_at")
            values = {
                "feed_url": entry.get("feed_url"),
                "stage": _park_stage(entry),
                "failures": [dict(f) for f in entry.get("failures") or []],
                "parked_at": _moment(parked_at) if parked_at else None,
                "released_at": None,
            }
            stmt = insert(parked_items).values(park_key=key, **values)
            conn.execute(
                stmt.on_conflict_do_update(index_elements=[parked_items.c.park_key], set_=values)
            )
        _count("parked_items", "written")
        return result

    return _transact("parked_items", label, body, None)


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


# The language refusal the skip gate reads (item 46).


def latest_refusal(
    episode_id: str, *, conn: Optional[Connection] = None
) -> Optional[dict[str, Any]]:
    """The episode's newest ``language_refused`` outcome's detail, or ``None``. By time, then id:
    0079 inserts a refusal file's history after the live rows, with the file's own time."""
    return _read(
        lambda c: c.execute(
            select(run_item_outcomes.c.detail)
            .where(
                run_item_outcomes.c.outcome == "language_refused",
                run_item_outcomes.c.detail["episode_id"].astext == episode_id,
            )
            .order_by(run_item_outcomes.c.created_at.desc(), run_item_outcomes.c.outcome_id.desc())
            .limit(1)
        ).scalar_one_or_none(),
        conn,
    )


# The episode manifest (item 46): one row per episode and run directory, as the files are.

#: The manifest's top-level fields, in the order the file writes them.
MANIFEST_FIELDS = (
    "schema_version",
    "episode_id",
    "feed_id",
    "run_id",
    "generated_at",
    "stages",
    "quality_flags",
    "cost_usd_total",
    "git_sha",
    "git_dirty",
    "pipeline_composition_version",
    "updated_at",
)


def _manifest_doc(row: Any) -> dict[str, Any]:
    doc = {name: row._mapping[name] for name in MANIFEST_FIELDS}
    for name in ("generated_at", "updated_at"):
        doc[name] = doc[name].astimezone(timezone.utc).isoformat()
    doc["stages"] = dict(doc["stages"] or {})
    doc["quality_flags"] = list(doc["quality_flags"] or [])
    return doc


def manifest_of(
    episode_id: str, run_dir: str, *, conn: Optional[Connection] = None
) -> Optional[dict[str, Any]]:
    """The episode's manifest in ``run_dir`` as the file holds it, or ``None``."""
    row = _read(
        lambda c: c.execute(
            select(processing_manifests).where(
                processing_manifests.c.episode_id == episode_id,
                processing_manifests.c.run_dir == run_dir,
            )
        ).one_or_none(),
        conn,
    )
    return None if row is None else _manifest_doc(row)


def merge_manifest_stage(
    episode_id: str,
    run_dir: str,
    stage: str,
    block: Mapping[str, Any],
    *,
    identity: Mapping[str, Any],
    roll_up: Callable[[dict[str, Any]], Mapping[str, Any]],
    schema_version: int,
) -> Optional[dict[str, Any]]:
    """Set ``stages[stage]`` of the episode's manifest in ``run_dir`` and return the manifest.

    One statement merges the block into the row (created when the episode has none), and sets the
    ``identity`` fields the caller supplies (``feed_id``, ``run_id``, ``git_sha``, ``git_dirty``;
    a missing or empty one keeps what is held). The row stays locked by it while ``roll_up``
    computes the fields derived from the merged manifest (``quality_flags``, ``cost_usd_total``,
    ``pipeline_composition_version``), which a second statement writes in the same transaction.
    ``None`` with no pipeline database, or when the write failed (raised under the strict setting).
    """
    if not pipeline_is_configured():
        _count("processing_manifests", "not_configured")
        return None
    t = processing_manifests

    def body(conn: Connection) -> Optional[dict[str, Any]]:
        now = datetime.now(timezone.utc)
        given = {k: v for k, v in identity.items() if v not in (None, "")}
        stmt = insert(t).values(
            episode_id=episode_id,
            run_dir=run_dir,
            schema_version=schema_version,
            stages={stage: dict(block)},
            generated_at=now,
            updated_at=now,
            **given,
        )
        merged = conn.execute(
            stmt.on_conflict_do_update(
                index_elements=[t.c.episode_id, t.c.run_dir],
                set_={
                    "stages": t.c.stages.op("||")(stmt.excluded.stages),
                    "updated_at": stmt.excluded.updated_at,
                    **{k: stmt.excluded[k] for k in given},
                },
            ).returning(*t.c)
        ).one()
        doc = _manifest_doc(merged)
        derived = dict(roll_up(doc))
        conn.execute(
            update(t).where(t.c.episode_id == episode_id, t.c.run_dir == run_dir).values(**derived)
        )
        doc.update(derived)
        _count("processing_manifests", "written")
        return doc

    return _transact("processing_manifests", f"{run_dir}/{episode_id}/{stage}", body, None)


# The source events ``show_metadata`` folds (item 46).


def recent_source_events(
    source_natural_id: str, runs: int, *, conn: Optional[Connection] = None
) -> list[tuple[Optional[str], list[dict[str, Any]]]]:
    """The source's events of its ``runs`` newest runs (by their newest event's time, then its
    id), newest run first, each as ``(run name, events in time order)``. A run is named by its
    ``ingestion_runs`` key (its natural id less ``:<source>``); events of no known run are one
    group named ``None``. By time, not id: 0079 inserts the history after any live rows, with each
    event's own time."""
    newest = func.max(source_events.c.created_at)
    last_id = func.max(source_events.c.event_id)
    by_source = sources.c.natural_id == source_natural_id

    def body(c: Connection) -> list[tuple[Optional[str], list[dict[str, Any]]]]:
        top = c.execute(
            select(source_events.c.run_id, newest.label("newest"))
            .select_from(
                source_events.join(sources, sources.c.source_id == source_events.c.source_id)
            )
            .where(by_source)
            .group_by(source_events.c.run_id)
            .order_by(newest.desc(), last_id.desc())
            .limit(runs)
        ).all()
        if not top:
            return []
        wanted = [r.run_id for r in top]
        held = [w for w in wanted if w is not None]
        rows = c.execute(
            select(source_events.c.run_id, ingestion_runs.c.natural_id, source_events.c.event)
            .select_from(
                source_events.join(
                    sources, sources.c.source_id == source_events.c.source_id
                ).outerjoin(ingestion_runs, ingestion_runs.c.run_id == source_events.c.run_id)
            )
            .where(
                by_source,
                or_(
                    source_events.c.run_id.in_(held) if held else false(),
                    source_events.c.run_id.is_(None) if None in wanted else false(),
                ),
            )
            .order_by(source_events.c.created_at, source_events.c.event_id)
        ).all()
        names: dict[Optional[int], Optional[str]] = {None: None}
        grouped: dict[Optional[int], list[dict[str, Any]]] = {w: [] for w in wanted}
        suffix = f":{source_natural_id}"
        for row in rows:
            natural = row.natural_id
            if natural is not None and natural.endswith(suffix):
                natural = natural[: -len(suffix)]
            names[row.run_id] = natural
            grouped[row.run_id].append(dict(row.event))
        return [(names.get(w), grouped[w]) for w in wanted]

    return _read(body, conn)


# What ``corpus-status`` reports per source (item 46).


def source_run_status(*, conn: Optional[Connection] = None) -> list[dict[str, Any]]:
    """Each source's newest run and its failed episodes, by source natural id: ``natural_id``,
    ``title``, ``rss_url`` (its newest item's stated feed URL, or ``None``), ``run`` (the run's
    key), ``run_status``, ``run_at``, ``failed_episodes`` and ``sample_error`` (the first failed
    episode's error, 200 characters). A source with no run has ``None`` and 0 there."""
    newest = (
        select(
            ingestion_runs.c.run_id,
            ingestion_runs.c.source_id,
            ingestion_runs.c.natural_id,
            ingestion_runs.c.status,
            ingestion_runs.c.created_at,
        )
        .where(ingestion_runs.c.source_id.is_not(None), ingestion_runs.c.job_kind.is_(None))
        .distinct(ingestion_runs.c.source_id)
        .order_by(
            ingestion_runs.c.source_id,
            ingestion_runs.c.created_at.desc(),
            ingestion_runs.c.run_id.desc(),
        )
        .subquery("newest")
    )
    failed = and_(
        run_item_outcomes.c.run_id == newest.c.run_id, run_item_outcomes.c.outcome == "failed"
    )
    rss_url = (
        select(content_items.c.source_attrs["feed_rss_url"].astext)
        .where(
            content_items.c.source_id == sources.c.source_id,
            content_items.c.source_attrs.has_key("feed_rss_url"),  # noqa: W601 - JSONB ?
        )
        .order_by(content_items.c.item_id.desc())
        .limit(1)
        .scalar_subquery()
    )
    stmt = (
        select(
            sources.c.natural_id,
            sources.c.title,
            rss_url.label("rss_url"),
            newest.c.natural_id.label("run"),
            newest.c.status.label("run_status"),
            newest.c.created_at.label("run_at"),
            select(func.count())
            .select_from(run_item_outcomes)
            .where(failed)
            .scalar_subquery()
            .label("failed_episodes"),
            select(run_item_outcomes.c.detail["error_message"].astext)
            .where(failed, run_item_outcomes.c.detail.has_key("error_message"))  # noqa: W601
            .order_by(run_item_outcomes.c.outcome_id)
            .limit(1)
            .scalar_subquery()
            .label("sample_error"),
        )
        .select_from(sources.outerjoin(newest, newest.c.source_id == sources.c.source_id))
        .order_by(sources.c.natural_id)
    )
    out = []
    for row in _read(lambda c: c.execute(stmt).all(), conn):
        doc = dict(row._mapping)
        suffix = f":{doc['natural_id']}"
        if doc["run"] and doc["run"].endswith(suffix):
            doc["run"] = doc["run"][: -len(suffix)]
        doc["run_at"] = _iso(doc["run_at"])
        doc["failed_episodes"] = int(doc["failed_episodes"] or 0)
        if doc["sample_error"]:
            doc["sample_error"] = cap_reason(str(doc["sample_error"]), 200)
        out.append(doc)
    return out
