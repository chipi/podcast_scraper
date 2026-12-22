"""Publish or unpublish a show: ``PUT /api/feeds/audience`` (RFC-138 §2, §5).

One entry of ``feeds.spec.yaml`` changes its ``audience``; its source row and every item of it
follow (``db.audience.sync``), and the corpus revision moves, which is in the catalog token, so
every cache keyed on it (the catalog, the news items, the KG and slug indexes, and the
``perf_cache`` namespaces keyed on ``corpus_mtime``) is rebuilt on its next read. The rows, the
revision and the file change together: the file is written inside the rows' transaction and put
back when the transaction does not commit.

The projections (entity counts, rankings, cluster reach) are built over public shows only (RFC-138
§4), so a publish changes them too: after the response, the route runs the same build a pipeline
batch runs (``projections.after_batch``). It takes the build lease; when another build holds it,
the next batch's build covers the change, and the published projections stay as they were.

Mounted beside ``/api/feeds`` on the operator control plane, under its write guard (an admin
session or the operator key, ``OperatorWriteGuard``), which audits WHO; this route adds the value
before and after to that record, as the overrides do. The feed is named by its URL in the query,
as ``/api/feeds/overrides/feed`` names it: a URL in a path segment would need double encoding.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, ValidationError

from podcast_scraper.rss.feeds_spec import (
    dump_feeds_spec_yaml,
    FEEDS_SPEC_DEFAULT_BASENAME,
    FeedsSpecDocument,
    load_feeds_spec_file,
)
from podcast_scraper.server.atomic_write import atomic_write_text
from podcast_scraper.server.routes.feed_overrides import _audit, _PATH_DOC, _root

logger = logging.getLogger(__name__)

router = APIRouter(tags=["feeds"])

#: Seconds to wait before each retry of a build another holder's lease refused (a batch's own
#: build, in the pipeline's process). The last refusal is the WARNING.
_RETRY_WAITS = (2.0, 5.0, 10.0)

# Flips while a build runs coalesce (batch 4 item 43): the rehearsal's five flips 3 s apart got one
# build, the other four refused by its lease, and the counts missed the last flip until the next
# batch. A flip now records itself and returns when this process's loop is building; the loop
# builds again after each build while flips came in, so the last build reads the final state.
_flips_lock = threading.Lock()
_flips: Dict[str, str] = {}
_building = False


class AudienceBody(BaseModel):
    """``PUT /api/feeds/audience``'s body: the show's new audience, nothing else."""

    model_config = ConfigDict(extra="forbid")

    audience: Literal["public", "review"]


def _spec(root: Path) -> tuple[Path, str, FeedsSpecDocument]:
    path = root / FEEDS_SPEC_DEFAULT_BASENAME
    if not path.is_file():
        raise HTTPException(
            status_code=404, detail=f"No {FEEDS_SPEC_DEFAULT_BASENAME} at the root."
        )
    text = path.read_text(encoding="utf-8")
    try:
        return path, text, load_feeds_spec_file(path)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=f"The feeds spec is invalid: {exc}") from exc


def set_audience(root: Path, url: str, audience: str) -> Dict[str, Any]:
    """The entry at ``url`` set to ``audience``, its rows synced and the revision bumped, the file
    written in the same transaction. 404 for no such entry; 503 without a pipeline database."""
    from podcast_scraper.db import audience as rows_audience
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.settings import pipeline_is_configured
    from podcast_scraper.upgrade.rows import bump_corpus_revision

    if not pipeline_is_configured():
        raise HTTPException(
            status_code=503, detail="Publishing needs the pipeline database (the rows hold it)."
        )
    path, text_before, doc = _spec(root)
    want = url.strip()
    found = [n for n, e in enumerate(doc.feeds) if e.url == want]
    if not found:
        raise HTTPException(status_code=404, detail=f"No feeds.spec.yaml entry for {want}.")
    n = found[0]
    before = doc.feeds[n].audience
    entry = doc.feeds[n].model_copy(update={"audience": audience})
    feeds = [*doc.feeds[:n], entry, *doc.feeds[n + 1 :]]
    updated = doc.model_copy(update={"feeds": feeds})
    wrote = False
    try:
        with pipeline_rw_engine().begin() as conn:
            report = rows_audience.sync(conn, [entry])
            bumped = report.moved and bump_corpus_revision(conn)
            if before != audience:
                atomic_write_text(path, dump_feeds_spec_yaml(updated))
                wrote = True
    except Exception:
        if wrote:
            atomic_write_text(path, text_before)
            logger.error("feed audience: the rows did not commit; %s restored", path.name)
        raise
    change = report.changed[0] if report.changed else None
    return {
        "url": want,
        "before": before,
        "after": audience,
        "items": change.items if change else 0,
        "source_before": change.before if change else None,
        "not_ingested": bool(report.not_ingested),
        "revision_bumped": bumped,
    }


def _rebuild_projections(url: str, after: str) -> None:
    """The projections build after a publish; a build that does not publish is a WARNING naming
    the feed, so counts that still miss (or still include) it are visible (database, 2026-12-10).
    Flips while this process builds coalesce into one more build (``_flips``)."""
    global _building
    with _flips_lock:
        _flips[url] = after
        if _building:
            return
        _building = True
    try:
        while True:
            with _flips_lock:
                if not _flips:
                    # Under the same lock as the flips: a flip after this starts its own loop.
                    _building = False
                    return
                flipped = dict(_flips)
                _flips.clear()
            outcome = _build_retrying()
            if outcome not in ("published", "unchanged"):
                for feed, audience in flipped.items():
                    logger.warning(
                        "feed audience: %s set %s, but the projections build was %s; its counts "
                        "follow at the next batch's build",
                        feed,
                        audience,
                        outcome,
                    )
    except BaseException:
        # A failed build must not leave later flips waiting on a loop that is gone.
        with _flips_lock:
            _building = False
        raise


def _build_retrying() -> str:
    """One build; refused by another holder's lease, wait (``_RETRY_WAITS``) and build again."""
    from podcast_scraper.db import projections

    outcome = projections.after_batch()
    for wait in _RETRY_WAITS:
        if outcome != "lease_refused":
            break
        time.sleep(wait)
        outcome = projections.after_batch()
    return outcome


@router.put("/feeds/audience")
def put_feed_audience(
    request: Request,
    body: AudienceBody,
    background: BackgroundTasks,
    path: str = Query(..., description=_PATH_DOC),
    url: str = Query(..., min_length=1, description="The feed's URL, as its spec entry states it."),
) -> Dict[str, Any]:
    """Publish (``public``) or unpublish (``review``) one feed."""
    result = set_audience(_root(request, path), url, body.audience)
    _audit(
        request,
        action="feed_audience_set",
        feed=result["url"],
        before=result["before"],
        after=result["after"],
        items=result["items"],
    )
    if result["revision_bumped"]:
        background.add_task(_rebuild_projections, result["url"], result["after"])
    return result
