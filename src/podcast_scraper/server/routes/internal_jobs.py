"""Internal job enqueue: the MCP server's ``reenrich`` / ``reindex`` (the operator, 2026-11-29).

The job registry is the ``corpus.jobs`` table, written only by a process with the ``pipeline_rw``
URL. The MCP server holds only ``corpus_ro`` and a read-only corpus mount, so it asks this api to
enqueue. Mounted under ``/internal`` and gated by a shared token (``INTERNAL_JOBS_TOKEN``) in the
``X-Internal-Token`` header, as the outbox seam is; a separate token from the MCP's verify token,
since this one opens a write. No token configured: 503, so an unconfigured deployment never
exposes it. The caller's own check (the MCP's admin gate) happens before the call.

A job always lands queued (``force_queued``), as the MCP's enqueue did: the api's drain promotes
and spawns it. The enrichment profile and ``--with-ml`` are derived here from the corpus's
operator config, with the same refusal as ``POST /api/jobs/enrichment``.
"""

from __future__ import annotations

import asyncio
import hmac

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status

from podcast_scraper.server.jobs import enqueue_enrichment_job, enqueue_reindex_job
from podcast_scraper.server.routes.enrichment import _corpus_and_operator
from podcast_scraper.server.schemas import (
    InternalEnrichmentJobBody,
    InternalJobQueued,
    InternalReindexJobBody,
)

router = APIRouter(tags=["internal"])


def require_jobs_token(
    request: Request, x_internal_token: str | None = Header(default=None)
) -> None:
    """Gate on the shared ``INTERNAL_JOBS_TOKEN``. 503 when unconfigured, 401 on mismatch."""
    configured = getattr(request.app.state, "internal_jobs_token", "") or ""
    if not configured:
        raise HTTPException(status_code=503, detail="internal jobs not configured")
    if not hmac.compare_digest(x_internal_token or "", configured):
        raise HTTPException(status_code=401, detail="invalid internal token")


@router.post(
    "/jobs/enrichment",
    response_model=InternalJobQueued,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_jobs_token)],
)
async def enqueue_enrichment(
    request: Request, body: InternalEnrichmentJobBody | None = None
) -> InternalJobQueued:
    """Queue a corpus enrichment pass; ``force`` is the full re-derive."""
    from podcast_scraper.enrichment.spawn_params import (
        derive_enrichment_job_params,
        enrichment_submit_refusal,
    )

    body = body or InternalEnrichmentJobBody()
    corpus, operator_yaml = _corpus_and_operator(request, None)
    profile, with_ml = await asyncio.to_thread(derive_enrichment_job_params, operator_yaml)
    refusal = await asyncio.to_thread(enrichment_submit_refusal, profile, operator_yaml)
    if refusal is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=refusal)
    rec = await asyncio.to_thread(
        enqueue_enrichment_job,
        corpus,
        operator_yaml=operator_yaml,
        profile=profile,
        with_ml=with_ml,
        force=body.force,
        force_queued=True,
    )
    return InternalJobQueued.from_record(rec)


@router.post(
    "/jobs/reindex",
    response_model=InternalJobQueued,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_jobs_token)],
)
async def enqueue_reindex(
    request: Request, body: InternalReindexJobBody | None = None
) -> InternalJobQueued:
    """Queue a corpus vector reindex; ``rebuild`` is the full drop-and-rebuild."""
    body = body or InternalReindexJobBody()
    corpus, operator_yaml = _corpus_and_operator(request, None)
    rec = await asyncio.to_thread(
        enqueue_reindex_job, corpus, rebuild=body.rebuild, operator_yaml=operator_yaml
    )
    return InternalJobQueued.from_record(rec)
