"""GET /api/search — semantic corpus search (viewer API)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import anyio
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search.capability import structured_corpus_search
from podcast_scraper.search.compare import (
    BriefingPack as CompareBriefingPack,
    compare_subjects,
    SubjectRef as CompareSubjectRef,
)
from podcast_scraper.search.groupings import search_operators
from podcast_scraper.search.query_log import append_query_event
from podcast_scraper.server.audience_filter import (
    audience_for,
    AUDIENCE_QUERY_DESCRIPTION,
    AudienceFilter,
    keeps,
)
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.query_enricher_helper import apply_query_enrichers
from podcast_scraper.server.schemas import (
    CompareBriefingPackModel,
    CompareSubjectRefModel,
    CorpusSearchApiResponse,
    CorpusSearchLiftStatsModel,
    SearchClusterGroupModel,
    SearchCompareRequest,
    SearchCompareResponse,
    SearchConsensusPairModel,
    SearchHitModel,
)
from podcast_scraper.server.viewer_access import operator_viewer

# Valid values for the ``operator`` query param — anything else is treated as
# a no-op (endpoint returns the plain top-k page and ``operator=null``).
_VALID_OPERATORS = frozenset({"cluster", "consensus"})

logger = logging.getLogger(__name__)

router = APIRouter(tags=["search"])

# Serialize native LanceDB access across requests. Search / compare / operators
# run their ~100 ms native work in a threadpool (so the event loop stays free for
# the page-load request burst — fixes the ~570 ms first-query-per-page
# contention, #1276), but this semaphore keeps at most ONE native read in flight
# at a time. That preserves the single-flight invariant the api has always had
# (search used to block the single-worker event loop), so we do NOT reintroduce
# the concurrent-native-access class of crash (#1205). Do not raise the bound
# without a soak test that actually produces simultaneous native reads.
_LANCE_GATE = anyio.Semaphore(1)


def _resolve_corpus_root(path: str | None, fallback: Path | None) -> Path | None:
    if path is not None and str(path).strip():
        return resolve_corpus_path_param(path, fallback)
    return fallback


def _news_hits(
    root: Path,
    q: str,
    top_k: int,
    since: str | None,
    embedding_model: str | None,
    *,
    audience: AudienceFilter = "all",
    viewer: Viewer,
) -> list[SearchHitModel]:
    """News hits for ``q`` (RFC-134 §9): one per item, built from the item's metadata now, so an
    item whose ``serveable`` became ``none`` is dropped and no chunk text is ever returned.
    ``audience`` narrows an admin's to the sources in review or the published ones (RFC-138
    §6.1)."""
    from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend
    from podcast_scraper.search.hybrid_search import lance_index_dir
    from podcast_scraper.search.news_index import search_news
    from podcast_scraper.server.news_access import cached_served_items
    from podcast_scraper.server.schemas import NewsItem

    lance_dir = lance_index_dir(root)
    if not lance_dir.is_dir():
        return []
    meta = LanceDBBackend(str(lance_dir)).read_index_meta() or {}
    model_id = (embedding_model or "").strip() or str(meta.get("embedding_model") or "")
    if not model_id:
        return []
    shown = {
        i["item_id"]: i
        for i in cached_served_items(root, viewer=viewer)
        if keeps(i.get("audience"), audience, viewer)
    }
    out: list[SearchHitModel] = []
    try:
        found = search_news(lance_dir, q, model_id, top_k=top_k, since=since)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    for item_id, score in found:
        item = shown.get(item_id)
        if item is None:
            continue
        out.append(
            SearchHitModel(
                doc_id=item_id,
                score=score,
                content_type="news_article",
                news_item=NewsItem(**item),
                # source_id is the hit's graph node (n-source-id): an item's node id is its
                # natural id, which for a news item is the metadata's item_id.
                metadata={
                    "doc_type": "news_article",
                    "item_id": item_id,
                    "source_id": item_id,
                    "audience": audience_for(viewer, item.get("audience")),
                },
                text="",
                source_tier="news",
            )
        )
    return out


async def _news_only_response(
    root: Path,
    q: str,
    top_k: int,
    since: str | None,
    embedding_model: str | None,
    want_news: bool,
    *,
    audience: AudienceFilter = "all",
    viewer: Viewer,
) -> CorpusSearchApiResponse:
    """A search that asked for no podcast type: news hits only (or none)."""
    if not want_news:
        return CorpusSearchApiResponse(query=q, results=[], query_type="semantic")
    async with _LANCE_GATE:
        hits = await run_in_threadpool(
            _news_hits, root, q, top_k, since, embedding_model, audience=audience, viewer=viewer
        )
    return CorpusSearchApiResponse(query=q, results=hits, query_type="semantic")


@router.get("/search", response_model=CorpusSearchApiResponse)
async def search_corpus(
    request: Request,
    q: str = Query(min_length=1, description="Natural-language query."),
    path: str | None = Query(
        default=None,
        description="Corpus output dir (contains search/). Omit to use server default.",
    ),
    type_filters: list[str] | None = Query(
        default=None,
        alias="type",
        description=(
            "Restrict to doc_type (insight, quote, …). Repeat param or comma-separated values."
        ),
    ),
    feed: str | None = Query(default=None, description="Substring match on feed_id."),
    since: str | None = Query(default=None, description="Publish date on/after (YYYY-MM-DD)."),
    speaker: str | None = Query(default=None, description="Speaker substring (quotes / insights)."),
    topic: str | None = Query(
        default=None,
        description=(
            "Topic substring (kg_topic id/text; insight ABOUT edges). Server-side "
            "counterpart to SearchTopicChip; retires the S1 client-side fallback."
        ),
    ),
    episode_id: str | None = Query(
        default=None,
        description=(
            "Exact episode_id scope (Search v3 §S6). Enables the 'Search within "
            "this episode' rail launcher on EpisodeDetailPanel — every hit's "
            "``metadata.episode_id`` must equal this value. Corpus-stable id "
            "match (not substring); rail always knows the exact target."
        ),
    ),
    grounded_only: bool = Query(default=False),
    content_types: list[str] | None = Query(
        default=None,
        description=(
            "Content types to search (repeat the param): ``podcast_episode`` (the default) and "
            "``news_article`` (RFC-134 §9). Without it the answer is exactly the podcast search. "
            "``since`` applies to news too; ``episode_id`` and ``grounded_only`` leave news out; "
            "the other filters apply to podcast hits only."
        ),
    ),
    top_k: int = Query(default=10, ge=1, le=100),
    embedding_model: str | None = Query(
        default=None,
        description="Optional override; should match index model for reliable scores.",
    ),
    dedupe_kg_surfaces: bool = Query(
        default=True,
        description=(
            "When true, collapse duplicate kg_entity/kg_topic rows with the same embedded text "
            "(best score kept; metadata lists merged episode ids)."
        ),
    ),
    enrich_results: bool = Query(
        default=False,
        description=(
            "RFC-088 Phase 4: run the installed extensions' QueryEnricher chain over results; "
            "with none installed the hits pass through unmodified."
        ),
    ),
    operator: str | None = Query(
        default=None,
        description=(
            "Search v3 §S4b result-set operator: ``cluster`` (group by topic / theme "
            "cluster) or ``consensus`` (read enrichments/topic_consensus.json and "
            "filter pairs to topics in the hit set). Both run Python-side AFTER the "
            "hybrid pipeline returns — no new native combine site. Anything else, or an "
            "operator no installed extension provides, is treated as no operator (plain "
            "top-k response, ``operator=null``)."
        ),
    ),
    audience: AudienceFilter = Query(default="all", description=AUDIENCE_QUERY_DESCRIPTION),
    viewer: Viewer = Depends(operator_viewer),
) -> CorpusSearchApiResponse:
    """Semantic corpus search.

    Routes through the two-tier hybrid ``RetrievalLayer`` over the LanceDB index — the
    single search path (RFC-090 Phase 2 / ADR-099, #995; FAISS retired). When no usable
    index exists the response carries ``error="no_index"``.
    """
    fallback = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(path, fallback)
    if root is None:
        return CorpusSearchApiResponse(query=q, error="no_corpus_path")

    doc_types: list[str] | None = None
    if type_filters:
        flat: list[str] = []
        for item in type_filters:
            for part in item.split(","):
                p = part.strip()
                if p:
                    flat.append(p)
        doc_types = flat or None

    wanted = {t.strip() for item in (content_types or []) for t in item.split(",") if t.strip()}
    wanted = wanted or {"podcast_episode"}
    want_news = "news_article" in wanted and not episode_id and not grounded_only
    if "podcast_episode" not in wanted:
        return await _news_only_response(
            root, q, top_k, since, embedding_model, want_news, audience=audience, viewer=viewer
        )

    # Run the native hybrid search off the event loop (keeps the loop free for
    # the page-load burst) but serialized via _LANCE_GATE (single-flight; #1205).
    async with _LANCE_GATE:
        outcome = await run_in_threadpool(
            structured_corpus_search,
            root,
            q,
            doc_types=doc_types,
            feed=feed,
            since=since,
            speaker=speaker,
            topic=topic,
            episode_id=episode_id,
            grounded_only=grounded_only,
            top_k=top_k,
            embedding_model=embedding_model,
            dedupe_kg_surfaces=dedupe_kg_surfaces,
            audience=audience,
            viewer=viewer,
        )

    if outcome["error"]:
        return CorpusSearchApiResponse(
            query=q,
            results=[],
            error=outcome["error"],
            detail=outcome["detail"],
        )

    hits = [
        SearchHitModel(
            doc_id=str(r["doc_id"]),
            score=float(r["score"]),
            metadata=dict(r["metadata"] or {}),
            text=str(r["text"]),
            source_tier=str(r["source_tier"]),
            supporting_quotes=r["supporting_quotes"],
            lifted=r["lifted"],
        )
        for r in outcome["results"]
    ]
    if want_news:
        async with _LANCE_GATE:
            news_hits = await run_in_threadpool(
                _news_hits, root, q, top_k, since, embedding_model, audience=audience, viewer=viewer
            )
        hits = sorted([*hits, *news_hits], key=lambda h: -h.score)[: max(top_k, len(hits))]
    stats_raw = outcome["lift_stats"]
    lift_stats: CorpusSearchLiftStatsModel | None = None
    if isinstance(stats_raw, dict):
        try:
            th = int(stats_raw.get("transcript_hits_returned", 0))
            la = int(stats_raw.get("lift_applied", 0))
            lift_stats = CorpusSearchLiftStatsModel(
                transcript_hits_returned=max(0, th),
                lift_applied=max(0, la),
            )
        except (TypeError, ValueError):
            lift_stats = None
    query_type = str(outcome["query_type"])
    if enrich_results:
        await apply_query_enrichers(request, root, q, hits)
    # ------------------------------------------------------------------
    # Search v3 §S4b — result-set operators (cluster / consensus).
    #
    # Both surfaces are additive and Python-side only. Errors here NEVER
    # break the response — a failed aggregation logs + degrades to null
    # (so the caller renders the plain top-k page).
    # ------------------------------------------------------------------
    operator_key: str | None = None
    clusters: list[SearchClusterGroupModel] | None = None
    consensus_pairs: list[SearchConsensusPairModel] | None = None
    operators = search_operators() if operator else {}
    if operator and operator.strip().lower() in _VALID_OPERATORS.intersection(operators):
        operator_key = operator.strip().lower()
        hit_dicts = [{"doc_id": h.doc_id, "metadata": dict(h.metadata)} for h in hits]
        try:
            # Off the event loop too (these read corpus files + cluster); no
            # LanceDB native access, so no gate needed — just don't block.
            rows = await run_in_threadpool(operators[operator_key], hit_dicts, root)
            if operator_key == "cluster":
                clusters = [SearchClusterGroupModel(**row) for row in rows]
            elif operator_key == "consensus":
                consensus_pairs = [SearchConsensusPairModel(**p) for p in rows]
        except Exception as exc:  # noqa: BLE001 — never break /api/search
            logger.warning("operator %r failed: %s", operator_key, exc)
            if operator_key == "cluster":
                clusters = []
            else:
                consensus_pairs = []
    # FR6.2 — record search activity (timestamp + intent only). Best-effort. Off the event loop:
    # served from rows it is a database insert. After the last read: a read that waits on a build
    # runs the request again (build_wait), and one logged before it was logged once per wait.
    await run_in_threadpool(append_query_event, root, query_type)
    return CorpusSearchApiResponse(
        query=q,
        results=hits,
        query_type=query_type,
        lift_stats=lift_stats,
        operator=operator_key,
        clusters=clusters,
        consensus_pairs=consensus_pairs,
    )


def _pack_to_model(pack: Any) -> CompareBriefingPackModel:
    """Adapt ``search.compare.BriefingPack`` (dataclass) → Pydantic model."""
    return CompareBriefingPackModel(
        subject=CompareSubjectRefModel(
            kind=pack.subject.kind,
            id=pack.subject.id,
            label=pack.subject.label,
        ),
        query=pack.query,
        query_type=pack.query_type,
        rendered=pack.rendered,
        token_count=pack.token_count,
        max_tokens=pack.max_tokens,
        top_insight_id=pack.top_insight_id,
        top_insight_text=pack.top_insight_text,
        supporting_segment_ids=list(pack.supporting_segment_ids),
        supporting_segment_texts=list(pack.supporting_segment_texts),
        coverage_summary=dict(pack.coverage_summary),
        confidence_p50=float(pack.confidence_p50),
        result_count=int(pack.result_count),
        grounded=bool(pack.grounded),
    )


@router.post("/search/compare", response_model=SearchCompareResponse)
async def search_compare(
    request: Request,
    body: SearchCompareRequest,
    viewer: Viewer = Depends(operator_viewer),
) -> SearchCompareResponse:
    """Search v3 §S8 — Compare 2 subjects.

    Wraps ``search.compare.compare_subjects`` (which itself wraps the
    ``build_briefing_pack`` twice — one call per side). Judge summary is
    deterministic (no LLM) and muted when either side is ungrounded.
    """

    def _empty_pack(subject_model: CompareSubjectRefModel) -> CompareBriefingPack:
        return CompareBriefingPack(
            subject=CompareSubjectRef(
                kind=subject_model.kind,
                id=subject_model.id,
                label=subject_model.label,
            ),
            query=body.q,
            max_tokens=body.max_tokens,
        )

    fallback = getattr(request.app.state, "output_dir", None)
    root = _resolve_corpus_root(body.path, fallback)
    if root is None:
        return SearchCompareResponse(
            pack_a=_pack_to_model(_empty_pack(body.subject_a)),
            pack_b=_pack_to_model(_empty_pack(body.subject_b)),
            judge_summary=None,
            error="no_corpus_path",
        )

    # compare runs TWO native subject-scoped searches; off the loop, serialized
    # via the same single-flight gate as /api/search (#1276 perf, #1205 safety).
    async with _LANCE_GATE:
        outcome = await run_in_threadpool(
            compare_subjects,
            root,
            CompareSubjectRef(
                kind=body.subject_a.kind, id=body.subject_a.id, label=body.subject_a.label
            ),
            CompareSubjectRef(
                kind=body.subject_b.kind, id=body.subject_b.id, label=body.subject_b.label
            ),
            q=body.q,
            top_k=body.top_k,
            max_tokens=body.max_tokens,
            insight_types=body.insight_types,
            viewer=viewer,
        )
    return SearchCompareResponse(
        pack_a=_pack_to_model(outcome.pack_a),
        pack_b=_pack_to_model(outcome.pack_b),
        judge_summary=outcome.judge_summary,
        error=outcome.error,
        detail=outcome.detail,
    )
