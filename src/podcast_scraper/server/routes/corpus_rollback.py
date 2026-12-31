"""Operator corpus rollback: a run or an episode leaves the served corpus, and comes back (row 53).

A rollback is an operation on the corpus database's rows, not on files. It sets
``content_items.rolled_back`` on the items (``db.item_rollbacks``); ``served`` follows, so every
reader that applies the visibility rule stops showing them at once, and a receipt keeps each item's
row before and after, which the undo restores. Nothing reads or writes a file: the run's artifacts
stay where they are and nothing is moved to a trash.

- ``DELETE /api/corpus/episodes/{episode_id}``: one item, by its natural id.
- ``DELETE /api/corpus/runs/{run_id}?feed=<feed dir>``: a run's items of one feed. The feed is
  required: one API job's run id is shared by every feed it ran, and a run is never taken across
  feeds. The items are the union of what the run's outcomes name and what the item's own
  ``metadata_relative_path`` places in the run's dir (``found`` lists the natural ids of each
  set: ``path``, ``outcomes``, ``both``); only an item whose file is in another feed is a 409
  with nothing written.
- ``POST /api/corpus/rollbacks/{rollback_id}/undo``: clears the flag on the items the rollback
  took and keeps what was written since, or is a 409 naming the items that are no longer rolled
  back, would not be served as they were, or are held by a later rollback (a rollback that covers
  an item an earlier open one took records a claim on it, so rollbacks are undone last-first).
- ``GET /api/corpus/rollbacks?limit=&offset=``: a page of the rollbacks, newest first, open and
  undone.

``confirm`` must equal the id (the run id, the episode id or the rollback id); ``dry_run=true``
returns the plan and writes nothing. The write is one transaction under the pipeline sync's leases
(``corpus`` shared, each affected source exclusive: a 409 while a sync holds one, nothing written),
and moves the corpus revision. After the response the projections are built again
(``projections.after_batch``, as a publish does) and the incremental index job is queued: the rows
index build reads served items only and withdraws an item no longer served; it is never a full
rebuild. Search drops the hits of an unserved item at read time until that job has run.

Stale until their next build, which no rollback triggers: MCP's ``top_people`` and
``corpus_trending`` (stored builds, rebuilt nightly), and Player's related-episodes cache, which is
Player's to key on the catalog token (the revision moves). Mounted beside ``/api/feeds`` on the
operator control plane under its write guard (admin session or the operator key,
``OperatorWriteGuard``), which audits WHO; this route adds the target and what was taken to that
record, as the feed overrides do. A server with no pipeline database answers 503: the rows hold it.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Path as PathParam, Query, Request
from sqlalchemy.engine import Connection

from podcast_scraper.db import item_rollbacks as rollbacks, leases
from podcast_scraper.server.index_rebuild import NoJobQueue, queue_corpus_reindex, require_job_queue
from podcast_scraper.server.routes.feed_overrides import _audit

logger = logging.getLogger(__name__)

router = APIRouter(tags=["corpus"])

#: Run ids and feed dirs are timestamp / uuid / ``append_<hash>`` tokens and slugs, never path
#: separators: each is matched against stored paths, and a ``../..`` value has no business in one.
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def _require_safe(value: str, what: str) -> str:
    v = (value or "").strip()
    if not v or ".." in v or "/" in v or "\\" in v or not _SAFE_ID.match(v):
        raise HTTPException(status_code=400, detail=f"Invalid {what}.")
    return v


def _engine() -> Any:
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.settings import pipeline_is_configured

    if not pipeline_is_configured():
        raise HTTPException(
            status_code=503, detail="Rollback needs the pipeline database (the rows hold it)."
        )
    return pipeline_rw_engine()


def _actor(request: Request) -> str:
    who = getattr(request.state, "operator_who", None) or {}
    return str(who.get("via") or "none")


def _corpus_root(request: Request) -> Path:
    anchor = getattr(request.app.state, "output_dir", None)
    if anchor is None:
        raise HTTPException(status_code=400, detail="No corpus anchor configured.")
    return Path(os.path.normpath(os.path.realpath(str(anchor))))


def _refused(exc: Exception) -> HTTPException:
    if isinstance(exc, rollbacks.NotFound):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, rollbacks.Conflict):
        return HTTPException(status_code=409, detail={"detail": str(exc), "items": exc.items})
    if isinstance(exc, leases.LeaseRefused):
        return HTTPException(status_code=409, detail=f"A sync holds the corpus: {exc}")
    return HTTPException(status_code=409, detail=str(exc))


def _rebuild_projections(target: str) -> None:
    """The projections build after a rollback, as after a publish; one that does not publish is a
    WARNING naming the target, so counts that still include it are visible. A build another holds
    covers the change at the next batch."""
    from podcast_scraper.db import projections

    outcome = projections.after_batch()
    if outcome not in ("published", "unchanged"):
        logger.warning(
            "corpus rollback: %s changed, but the projections build was %s; its counts follow at "
            "the next batch's build",
            target,
            outcome,
        )


def _queue_index(request: Request, background: BackgroundTasks) -> Dict[str, Any]:
    """The incremental index job that withdraws the unserved items' rows; a failure to queue it is
    reported, not raised: the rows are already committed, and search hides the items meanwhile."""
    try:
        rec = queue_corpus_reindex(
            request.app, _corpus_root(request), rebuild=False, background=background
        )
    except Exception as exc:  # noqa: BLE001 - the rollback is done; say the job was not queued
        logger.warning("corpus rollback: the index job was not queued: %s", exc)
        return {"job_id": None, "status": "not_queued", "error": str(exc)}
    return {"job_id": str(rec["job_id"]), "status": str(rec["status"])}


def _after_commit(
    request: Request, background: BackgroundTasks, engine: Any, target: str
) -> tuple[int, Dict[str, Any]]:
    with engine.connect() as conn:
        served = rollbacks.served_podcast_items(conn)
    background.add_task(_rebuild_projections, target)
    return served, _queue_index(request, background)


def _plan_body(
    plan: rollbacks.Plan, conn: Connection, *, scope: str, target: str
) -> Dict[str, Any]:
    return {
        "dry_run": True,
        "scope": scope,
        "target": target,
        "would_withdraw": [c.natural_id for c in plan.fresh],
        "already_rolled_back": rollbacks.holders(conn, plan.already),
        "sources": plan.by_source(),
        "found_by": plan.found_by,
        "found": plan.found,
        "served_items": {
            "now": rollbacks.served_podcast_items(conn),
            "after": rollbacks.served_after(conn, plan),
        },
    }


def _roll(
    request: Request,
    background: BackgroundTasks,
    *,
    scope: str,
    target: str,
    feed: Optional[str],
    find: Callable[[Connection, bool], rollbacks.Plan],
    confirm: Optional[str],
    dry_run: bool,
) -> Dict[str, Any]:
    if not dry_run and confirm != target:
        raise HTTPException(
            status_code=400,
            detail=f"confirm must equal the {scope}_id being deleted ({target!r}).",
        )
    engine = _engine()
    if dry_run:
        try:
            with engine.connect() as conn:
                body = _plan_body(find(conn, False), conn, scope=scope, target=target)
        except (rollbacks.NotFound, rollbacks.Disagreement) as exc:
            raise _refused(exc) from None
        return {**body, **({"feed": feed} if feed else {})}
    # 503 before a change: an index job cannot be queued here, so the unserved items' rows would
    # stay in the index until some other job ran.
    try:
        require_job_queue(request.app)
    except NoJobQueue as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    try:
        done = rollbacks.roll_back_under_leases(
            engine,
            find,
            scope=scope,
            target=target,
            feed=feed,
            actor_kind=_actor(request),
        )
    except (
        rollbacks.NotFound,
        rollbacks.Disagreement,
        rollbacks.Conflict,
        leases.LeaseRefused,
    ) as exc:
        raise _refused(exc) from None
    _audit(
        request,
        action="corpus_rollback",
        scope=scope,
        target=target,
        feed=feed,
        rollback_id=done.rollback_id,
        withdrawn=len(done.items),
        already_rolled_back=len(done.already),
    )
    served, index = (
        _after_commit(request, background, engine, f"{scope} {target}")
        if done.items
        else (_served_now(engine), None)
    )
    return {
        "rollback_id": done.rollback_id,
        "scope": scope,
        "target": target,
        "feed": feed,
        "withdrawn": done.items,
        "already_rolled_back": done.already,
        "found_by": done.found_by,
        "found": done.found,
        "served_items": served,
        "index": index,
    }


def _served_now(engine: Any) -> int:
    with engine.connect() as conn:
        return rollbacks.served_podcast_items(conn)


@router.delete("/corpus/runs/{run_id}", responses={400: {}, 404: {}, 409: {}, 503: {}})
def delete_corpus_run(
    request: Request,
    background: BackgroundTasks,
    run_id: str,
    feed: str | None = Query(
        default=None, description="The feed dir under feeds/ (required: a run id spans feeds)."
    ),
    confirm: str | None = Query(default=None, description="Must equal run_id to confirm."),
    dry_run: bool = Query(default=False, description="Return the plan without writing anything."),
) -> Dict[str, Any]:
    """Roll back a run's items of one feed: not served, undoable, no file touched."""
    run = _require_safe(run_id, "run_id")
    if feed is None or not feed.strip():
        raise HTTPException(status_code=400, detail="feed is required: a run id spans feeds.")
    feed_dir = _require_safe(feed, "feed")
    return _roll(
        request,
        background,
        scope="run",
        target=run,
        feed=feed_dir,
        find=lambda conn, lock: rollbacks.run_plan(conn, run, feed_dir, lock=lock),
        confirm=confirm,
        dry_run=dry_run,
    )


@router.delete("/corpus/episodes/{episode_id}", responses={400: {}, 404: {}, 409: {}, 503: {}})
def delete_corpus_episode(
    request: Request,
    background: BackgroundTasks,
    episode_id: str,
    confirm: str | None = Query(default=None, description="Must equal episode_id to confirm."),
    dry_run: bool = Query(default=False, description="Return the plan without writing anything."),
) -> Dict[str, Any]:
    """Roll back one episode (the item whose natural id this is): not served, undoable."""
    return _roll(
        request,
        background,
        scope="episode",
        target=episode_id,
        feed=None,
        find=lambda conn, lock: rollbacks.episode_plan(conn, episode_id, lock=lock),
        confirm=confirm,
        dry_run=dry_run,
    )


@router.post("/corpus/rollbacks/{rollback_id}/undo", responses={400: {}, 404: {}, 409: {}, 503: {}})
def undo_corpus_rollback(
    request: Request,
    background: BackgroundTasks,
    rollback_id: int = PathParam(ge=1, le=2**63 - 1),
    confirm: str | None = Query(default=None, description="Must equal rollback_id to confirm."),
) -> Dict[str, Any]:
    """Put a rollback's items back as they were, or 409 naming the ones a later write changed."""
    if confirm != str(rollback_id):
        raise HTTPException(
            status_code=400,
            detail=f"confirm must equal the rollback_id being undone ({rollback_id!r}).",
        )
    engine = _engine()
    try:
        require_job_queue(request.app)
    except NoJobQueue as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    try:
        done = rollbacks.undo_under_leases(engine, rollback_id, actor_kind=_actor(request))
    except (rollbacks.NotFound, rollbacks.Conflict, leases.LeaseRefused) as exc:
        raise _refused(exc) from None
    _audit(
        request,
        action="corpus_rollback_undone",
        rollback_id=rollback_id,
        restored=len(done.items),
    )
    served, index = _after_commit(request, background, engine, f"rollback {rollback_id} undone")
    return {
        "rollback_id": rollback_id,
        "restored": done.items,
        "served_items": served,
        "index": index,
    }


@router.get("/corpus/rollbacks")
def list_corpus_rollbacks(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    """A page of the rollbacks, newest first: open ones (still holding their items out) and
    undone ones."""
    with _engine().connect() as conn:
        found = rollbacks.list_rollbacks(conn, limit=limit, offset=offset)
    return {"rollbacks": found, "limit": limit, "offset": offset}
