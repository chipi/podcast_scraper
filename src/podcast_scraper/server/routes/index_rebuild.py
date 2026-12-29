"""POST /api/index/rebuild — queue an index job (GitHub #507 follow-up; batch 5 P1)."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from podcast_scraper.server.index_rebuild import (
    CorpusRebuildGate,
    gate_for_corpus,
    newest_reindex_job,
    NoJobQueue,
    queue_corpus_reindex,
)
from podcast_scraper.server.jobs import STATUS_QUEUED, STATUS_RUNNING
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.routes.app_auth import require_viewer_access
from podcast_scraper.server.schemas import IndexRebuildAccepted

logger = logging.getLogger(__name__)

router = APIRouter(tags=["index"])


def _resolve_corpus_root(path: str | None, fallback: Path | None) -> Path | None:
    if path is not None and str(path).strip():
        return resolve_corpus_path_param(path, fallback)
    return fallback


def resolve_topic_cluster_threshold(request: Request, override: Optional[float] = None) -> float:
    """Threshold for the folded topic_clusters build: explicit override > server config >
    0.75 (the profile default; NOT the 0.35 viewer-validation small-fixture override)."""
    if override is not None:
        return float(override)
    cfg = getattr(request.app.state, "config", None)
    val = getattr(cfg, "topic_cluster_threshold", None) if cfg is not None else None
    return float(val) if val is not None else 0.75


#: Query parameters the route took while it built in its own thread. The queued job builds with
#: the corpus's own settings (its profile and operator YAML), so they are refused, not ignored.
_RETIRED_OVERRIDES = ("embedding_model", "vector_index_path", "vector_index_types")


@router.post(
    "/index/rebuild",
    response_model=IndexRebuildAccepted,
    status_code=202,
    responses={
        400: {"description": "No corpus, or a retired build override was sent"},
        503: {"description": "LanceDB unavailable, or this server runs no jobs queue"},
    },
)
def trigger_index_rebuild(
    request: Request,
    background: BackgroundTasks,
    path: str | None = Query(
        default=None,
        description="Corpus output dir (same as index/stats). Omit for server default.",
    ),
    rebuild: bool = Query(
        default=False,
        description="If true, delete the existing index dir and rebuild from scratch.",
    ),
) -> IndexRebuildAccepted:
    """Queue an index job (``corpus_reindex``) for the corpus; poll ``GET /api/index/stats``.

    The build runs as its own process when the jobs queue reaches it, never in the api (batch 5
    P1): a click during the nightly runs after it. A second identical request while the first
    is queued returns the same job.
    """
    sent = sorted(k for k in _RETIRED_OVERRIDES if k in request.query_params)
    if sent:
        raise HTTPException(
            status_code=400,
            detail=f"{', '.join(sent)}: no longer taken; the index job builds with the "
            "corpus's own profile and operator settings.",
        )
    try:
        import lancedb  # noqa: F401
    except ImportError:
        raise HTTPException(
            status_code=503,
            detail="LanceDB is not available in this Python environment.",
        ) from None

    fallback = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, fallback)
    if root is None:
        raise HTTPException(
            status_code=400,
            detail="Corpus path is required (query or server default).",
        )

    corpus_key = os.path.normpath(os.path.realpath(str(root.resolve())))
    try:
        rec = queue_corpus_reindex(
            request.app, Path(corpus_key), rebuild=rebuild, background=background
        )
    except NoJobQueue as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    return IndexRebuildAccepted(
        accepted=True,
        corpus_path=corpus_key,
        rebuild=rebuild,
        job_id=str(rec["job_id"]),
        status=str(rec["status"]),
    )


def _spawn_topic_clusters_thread(
    corpus_key: str, output_dir: str, *, threshold: float, gate: CorpusRebuildGate
) -> None:
    """(Re)build topic_clusters.json off the request thread; clear the gate in ``finally``."""
    err: Optional[str] = None
    try:
        from podcast_scraper.search.groupings import build_topic_clusters_for_corpus

        build_topic_clusters_for_corpus(output_dir, threshold=threshold)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Background topic-clusters rebuild failed for %s", corpus_key)
        err = str(exc)
    finally:
        gate.end(err)


@router.post(
    "/corpus/topic-clusters/rebuild",
    status_code=202,
    responses={
        404: {"description": "No installed extension provides themes"},
        409: {"description": "A rebuild is already running for this corpus"},
        503: {"description": "LanceDB unavailable"},
    },
)
def rebuild_topic_clusters(
    request: Request,
    path: str | None = Query(
        default=None, description="Corpus output dir. Omit for server default."
    ),
    threshold: float | None = Query(
        default=None, description="Cluster merge threshold; default = profile value (0.75)."
    ),
    _user=Depends(require_viewer_access),
) -> JSONResponse:
    """Regenerate ``search/topic_clusters.json`` without a full reindex (operator surface only).

    Compute/write route: lives with ``index_rebuild`` so it is tailnet-only and NEVER mounted on
    the public operator surface (the operator host). Reuses the per-corpus rebuild
    gate, so it is mutually exclusive with an index rebuild (both write ``search/``). Poll
    ``GET /api/corpus/topic-clusters`` for completion.
    """
    from podcast_scraper.search import groupings

    if not groupings.available():
        raise HTTPException(status_code=404, detail="Themes are not installed.")
    try:
        import lancedb  # noqa: F401
    except ImportError:
        raise HTTPException(status_code=503, detail="LanceDB is not available.") from None

    fallback = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, fallback)
    if root is None:
        raise HTTPException(status_code=400, detail="Corpus path is required (query or default).")

    corpus_key = os.path.normpath(os.path.realpath(str(root.resolve())))
    # The index job re-derives themes itself; one queued or running would race this thread on
    # search/ (the gate kept them apart while the index built in a thread here too).
    job = newest_reindex_job(Path(corpus_key))
    if job is not None and job.get("status") in (STATUS_QUEUED, STATUS_RUNNING):
        raise HTTPException(
            status_code=409,
            detail=f"Index job {job.get('job_id')} is {job.get('status')}; it rebuilds the themes.",
        )
    gate = gate_for_corpus(request.app, root)
    if not gate.try_begin():
        raise HTTPException(status_code=409, detail="A rebuild is already running for this corpus.")

    thread = threading.Thread(
        target=_spawn_topic_clusters_thread,
        name=f"topic-clusters-rebuild-{corpus_key}",
        kwargs={
            "corpus_key": corpus_key,
            "output_dir": corpus_key,
            "threshold": resolve_topic_cluster_threshold(request, threshold),
            "gate": gate,
        },
        daemon=True,
    )
    thread.start()
    return JSONResponse(status_code=202, content={"accepted": True, "corpus_path": corpus_key})
