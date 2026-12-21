"""GET /api/relational/* — relational corpus queries over the typed graph (RFC-094 §2, #882).

Thin FastAPI routes wrapping ``search.relational_queries``, one per query. Each traverses
the typed meaning-bearing edges of the cross-layer ``CorpusGraph`` (#874) to answer a
PRD-033 surface question — a person's stated positions, who said what about a topic, the
entities an insight mentions, a show's episodes, and the cross-show synthesis of a topic.

Corpus resolution and the ``path`` override mirror ``/api/search``. The graph is built
with ``derive_speaker_links=True`` so the synthesized ``STATES`` edges (Person→Insight)
exist for ``positions`` / ``who-said``; it is process-cached by ``get_corpus_graph``.

Served from rows, each route builds only its subject's scope (``scoped_corpus_graph``, plan row
49): the items naming the subject, plus a second hop for the 2-hop queries, newest first under the
cap. ``truncated`` says the cap cut the scope.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query, Request

from podcast_scraper.db.settings import corpus_served_from_rows
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import relational_queries as rq
from podcast_scraper.search.corpus_graph import get_corpus_graph
from podcast_scraper.search.relational_capability import rerank_relational_insights
from podcast_scraper.search.scoped_graph import scoped_corpus_graph
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.schemas import (
    InsightDetailResponse,
    RelatedNodeModel,
    RelationalGroupedResponse,
    RelationalListResponse,
    RelationalShowSource,
)
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["relational"])


def _resolve_corpus_root(path: str | None, fallback: Path | None) -> Path | None:
    if path is not None and str(path).strip():
        return resolve_corpus_path_param(path, fallback)
    return fallback


def _root_or_none(request: Request, path: str | None) -> Path | None:
    return _resolve_corpus_root(path, getattr(request.app.state, "output_dir", None))


def _graph_or_none(request: Request, path: str | None, **subject: Any) -> tuple[Any, bool]:
    """Resolve the corpus root and return the graph answering ``subject`` and whether the cap cut
    it, or ``(None, False)`` if unconfigured. Off rows, the whole cached graph, never cut."""
    root = _root_or_none(request, path)
    if root is None:
        return None, False
    # reconcile_hosts (#1056): names recurring network-feed hosts across a show so the
    # viewer's connectivity surfaces match the MCP's (one relational layer, two front-ends).
    if corpus_served_from_rows():
        # An aggregate, one answer for everyone (RFC-138 §4): the public view, as the MCP's.
        return scoped_corpus_graph(
            root,
            derive_speaker_links=True,
            reconcile_hosts=True,
            viewer=Viewer.PUBLIC,
            **subject,
        )
    return get_corpus_graph(root, derive_speaker_links=True, reconcile_hosts=True), False


def _episode_item(episode: str) -> str:
    return episode.partition("episode:")[2] or episode


def _maybe_rerank(
    request: Request,
    path: str | None,
    graph,
    subject_id: str,
    nodes: list[rq.RelatedNode],
    *,
    viewer: Viewer,
) -> list[rq.RelatedNode]:
    """Best-effort hybrid re-rank (shared capability), no-op when no corpus root resolves."""
    root = _root_or_none(request, path)
    if root is None:
        return nodes
    return rerank_relational_insights(root, graph, subject_id, nodes, viewer=viewer)


def _node(n: rq.RelatedNode) -> RelatedNodeModel:
    return RelatedNodeModel(
        id=n.id, type=n.type, text=n.text, show_id=n.show_id, episode_id=n.episode_id
    )


def _group(groups: dict[str, list[rq.RelatedNode]]) -> dict[str, list[RelatedNodeModel]]:
    return {key: [_node(n) for n in nodes] for key, nodes in groups.items()}


@router.get("/relational/positions", response_model=RelationalListResponse)
def positions(
    request: Request,
    person: str = Query(min_length=1, description="Canonical person id, e.g. person:jane-doe."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int = Query(default=20, ge=1, le=200),
    viewer: Viewer = Depends(operator_viewer),
) -> RelationalListResponse:
    """Insights a person *stated* (Person Landing, PRD-033 FR4.1)."""
    graph, truncated = _graph_or_none(request, path, entity_ids=[person])
    if graph is None:
        return RelationalListResponse(subject=person, error="no_corpus_path")
    nodes = _maybe_rerank(
        request, path, graph, person, rq.positions_of(graph, person, k=k), viewer=viewer
    )
    return RelationalListResponse(
        subject=person, truncated=truncated, results=[_node(n) for n in nodes]
    )


@router.get("/relational/insights-about", response_model=RelationalListResponse)
def insights_about(
    request: Request,
    entity: str = Query(min_length=1, description="Canonical person/org id the insights mention."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int = Query(default=20, ge=1, le=200),
    viewer: Viewer = Depends(operator_viewer),
) -> RelationalListResponse:
    """Insights that *mention* a person/org (entity grounding)."""
    graph, truncated = _graph_or_none(request, path, entity_ids=[entity])
    if graph is None:
        return RelationalListResponse(subject=entity, error="no_corpus_path")
    nodes = _maybe_rerank(
        request, path, graph, entity, rq.insights_about(graph, entity, k=k), viewer=viewer
    )
    return RelationalListResponse(
        subject=entity, truncated=truncated, results=[_node(n) for n in nodes]
    )


@router.get("/relational/topic-entities", response_model=RelationalListResponse)
def topic_entities(
    request: Request,
    topic: str = Query(min_length=1, description="Canonical topic id, e.g. topic:inflation."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int = Query(default=20, ge=1, le=200),
) -> RelationalListResponse:
    """Entities involved in a topic, ranked by mention frequency (Topic Entity View, FR4.2)."""
    graph, truncated = _graph_or_none(request, path, entity_ids=[topic])
    if graph is None:
        return RelationalListResponse(subject=topic, error="no_corpus_path")
    results = [_node(n) for n in rq.entities_in_topic(graph, topic, k=k)]
    return RelationalListResponse(subject=topic, truncated=truncated, results=results)


@router.get("/relational/entities-in", response_model=RelationalListResponse)
def entities_in(
    request: Request,
    insight: str = Query(min_length=1, description="Canonical insight id."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
) -> RelationalListResponse:
    """People/orgs an insight mentions (not its speaker)."""
    graph, truncated = _graph_or_none(request, path, insight_ids=[insight])
    if graph is None:
        return RelationalListResponse(subject=insight, error="no_corpus_path")
    results = [_node(n) for n in rq.entities_in(graph, insight)]
    return RelationalListResponse(subject=insight, truncated=truncated, results=results)


@router.get("/relational/episodes", response_model=RelationalListResponse)
def episodes(
    request: Request,
    podcast: str = Query(min_length=1, description="Canonical podcast id, e.g. podcast:my-show."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int | None = Query(default=None, ge=1, le=1000),
) -> RelationalListResponse:
    """A show's episodes (show navigation, PRD-033 FR3.3 / FR2.3)."""
    graph, truncated = _graph_or_none(request, path, source_ids=[podcast])
    if graph is None:
        return RelationalListResponse(subject=podcast, error="no_corpus_path")
    results = [_node(n) for n in rq.episodes_of(graph, podcast, k=k)]
    return RelationalListResponse(subject=podcast, truncated=truncated, results=results)


@router.get("/relational/related-insights", response_model=RelationalListResponse)
def related_insights(
    request: Request,
    insight: str = Query(min_length=1, description="Canonical insight id (the seed)."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int = Query(default=20, ge=1, le=200),
    viewer: Viewer = Depends(operator_viewer),
) -> RelationalListResponse:
    """Sibling insights sharing a topic or mentioned entity (Detail / Graph, FR4.3 / FR5)."""
    graph, truncated = _graph_or_none(request, path, insight_ids=[insight], second_hop="mentions")
    if graph is None:
        return RelationalListResponse(subject=insight, error="no_corpus_path")
    nodes = _maybe_rerank(
        request, path, graph, insight, rq.related_insights(graph, insight, k=k), viewer=viewer
    )
    return RelationalListResponse(
        subject=insight, truncated=truncated, results=[_node(n) for n in nodes]
    )


@router.get("/relational/insight-detail", response_model=InsightDetailResponse)
def insight_detail(
    request: Request,
    insight: str = Query(min_length=1, description="Canonical insight id."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
) -> InsightDetailResponse:
    """An insight's own text + supporting quotes + topics + mentioned entities.

    Resolves on the full corpus graph, so it works for an insight that isn't in the
    viewer's loaded slice (e.g. a corpus-wide timeline-mention drill).
    """
    graph, truncated = _graph_or_none(request, path, insight_ids=[insight])
    if graph is None:
        return InsightDetailResponse(subject=insight, error="no_corpus_path")
    detail = rq.insight_detail(graph, insight)
    if detail is None:
        return InsightDetailResponse(subject=insight, truncated=truncated, error="not_found")
    return InsightDetailResponse(
        subject=insight,
        truncated=truncated,
        text=detail.text,
        insight_type=detail.insight_type,
        grounded=detail.grounded,
        episode_id=detail.episode_id,
        show_id=detail.show_id,
        quotes=[_node(n) for n in detail.quotes],
        topics=[_node(n) for n in detail.topics],
        entities=[_node(n) for n in detail.entities],
    )


@router.get("/relational/episode-insights", response_model=RelationalListResponse)
def episode_insights(
    request: Request,
    episode: str = Query(min_length=1, description="Episode id (bare or episode: node id)."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int = Query(default=20, ge=1, le=200),
) -> RelationalListResponse:
    """Insights related to an episode's own insights (Episode Detail, FR4.3)."""
    graph, truncated = _graph_or_none(
        request, path, item_natural_ids=[_episode_item(episode)], second_hop="mentions"
    )
    if graph is None:
        return RelationalListResponse(subject=episode, error="no_corpus_path")
    results = [_node(n) for n in rq.episode_related_insights(graph, episode, k=k)]
    return RelationalListResponse(subject=episode, truncated=truncated, results=results)


@router.get("/relational/who-said", response_model=RelationalGroupedResponse)
def who_said(
    request: Request,
    topic: str = Query(min_length=1, description="Canonical topic id, e.g. topic:inflation."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int = Query(default=20, ge=1, le=200),
) -> RelationalGroupedResponse:
    """Per-person insights about a topic, keyed by person id (Topic Entity View, FR4.2)."""
    graph, truncated = _graph_or_none(request, path, entity_ids=[topic])
    if graph is None:
        return RelationalGroupedResponse(subject=topic, error="no_corpus_path")
    return RelationalGroupedResponse(
        subject=topic, truncated=truncated, groups=_group(rq.who_said(graph, topic, k=k))
    )


@router.get("/relational/cross-show", response_model=RelationalGroupedResponse)
def cross_show(
    request: Request,
    topic: str = Query(min_length=1, description="Canonical topic id, e.g. topic:inflation."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    per_show: int = Query(default=1, ge=1, le=50),
) -> RelationalGroupedResponse:
    """Top insight(s) per distinct show covering a topic — the corpus differentiator (FR3.2)."""
    graph, truncated = _graph_or_none(request, path, entity_ids=[topic])
    if graph is None:
        return RelationalGroupedResponse(subject=topic, error="no_corpus_path")
    groups = rq.cross_show_synthesis(graph, topic, per_show=per_show)
    sources = rq.show_sources(graph, groups.keys())
    return RelationalGroupedResponse(
        subject=topic,
        truncated=truncated,
        groups=_group(groups),
        sources={key: RelationalShowSource(**src) for key, src in sources.items()},
    )


@router.get("/relational/topics", response_model=RelationalListResponse)
def topics(
    request: Request,
    person: str = Query(min_length=1, description="Canonical person id, e.g. person:jane-doe."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int = Query(default=20, ge=1, le=200),
) -> RelationalListResponse:
    """Topics a person engages — the **structural** lens (#1055).

    person→STATES→insight→ABOUT→topic over the typed graph. NOTE: the **grounded**
    (quote-backed) lens is ``GET /api/cil/persons/{id}/topics`` — the two can differ
    (relational/* is graph traversal; cil/* is grounded GI). Choose by intent.
    """
    graph, truncated = _graph_or_none(request, path, entity_ids=[person])
    if graph is None:
        return RelationalListResponse(subject=person, error="no_corpus_path")
    return RelationalListResponse(
        subject=person,
        truncated=truncated,
        results=[_node(n) for n in rq.topics_of(graph, person, k=k)],
    )


@router.get("/relational/co-speakers", response_model=RelationalListResponse)
def co_speakers(
    request: Request,
    person: str = Query(min_length=1, description="Canonical person id."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int = Query(default=20, ge=1, le=200),
) -> RelationalListResponse:
    """People who speak on the same topics as a person — the social graph (#1055)."""
    graph, truncated = _graph_or_none(
        request, path, entity_ids=[person], second_hop="spoken_topics"
    )
    if graph is None:
        return RelationalListResponse(subject=person, error="no_corpus_path")
    return RelationalListResponse(
        subject=person,
        truncated=truncated,
        results=[_node(n) for n in rq.co_speakers(graph, person, k=k)],
    )


@router.get("/relational/related-topics", response_model=RelationalListResponse)
def related_topics(
    request: Request,
    topic: str = Query(min_length=1, description="Canonical topic id, e.g. topic:inflation."),
    path: str | None = Query(default=None, description="Corpus output dir; omit for default."),
    k: int = Query(default=20, ge=1, le=200),
) -> RelationalListResponse:
    """Topics that share insights with a topic — topic↔topic connectivity (#1055)."""
    graph, truncated = _graph_or_none(request, path, entity_ids=[topic])
    if graph is None:
        return RelationalListResponse(subject=topic, error="no_corpus_path")
    return RelationalListResponse(
        subject=topic,
        truncated=truncated,
        results=[_node(n) for n in rq.related_topics(graph, topic, k=k)],
    )
