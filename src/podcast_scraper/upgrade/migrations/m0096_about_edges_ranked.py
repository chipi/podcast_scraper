"""0096 — each insight keeps its best 2 ABOUT edges at a cosine of 0.25 or more, scored.

Record: ``docs/changes/0096_about_edges_ranked.md``. Common's topic alignment wrote one ABOUT edge
for every insight-topic pair, with no confidence (Common #222). Its fix ranks as the GI build does
(``rank_about_edges``, ``stages/gi/about_edges.py``): the best 2 topics per insight at a cosine of
0.25 or more, the cosine as the edge's confidence, none for an insight whose best topic is under
the floor. This applies that rule to the stored edges, from stored vectors alone, with no model:
the cosine of ``embeddings`` ``insight`` (the insight's natural id) and ``kg_topic`` (the item's
natural id, ``#``, the topic's) in the build's model.

An insight with no stored vector, or an ABOUT edge to a topic with none in its item, is left as it
is and counted: a later step handles those. A vector counts only if its ``text_hash`` is the hash of
the text the index embeds now (the insight's stripped text; the item node's
``kg_topic_embed_text``): a vector of an older text is as missing. ``insight_mentions.rank`` is the
entity's order of insights, not a topic's order in an insight, and is not written. Verify, in the
apply's transaction: no insight keeps more than 2 scorable edges, none under the floor, each with
its cosine as confidence. Undo restores the receipts.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from podcast_scraper.config_constants import DEFAULT_EMBEDDING_MODEL
from podcast_scraper.db.embeddings import text_hash
from podcast_scraper.search.indexer import kg_topic_embed_text

from ..rows import RowContext, RowMigration, RowResult

MIGRATION_ID = "0096_about_edges_ranked"

# Common's ABOUT_EDGE_DEFAULT_TOP_K and ABOUT_EDGE_DEFAULT_FLOOR (stages/gi/about_edges.py:26-27).
TOP_K = 2
FLOOR = 0.25
_CHUNK = 2000

_IDS = text(
    "select distinct insight_id from corpus.insight_mentions where kind = 'ABOUT'"
    " order by insight_id"
)
_EDGES = text(
    "select m.insight_id, m.entity_id, m.item_id, m.confidence, i.text as itext,"
    " iv.vector as ivec, iv.text_hash as ihash, n.props as nprops, tv.vector as tvec,"
    " tv.text_hash as thash from corpus.insight_mentions m"
    " join corpus.insights i on i.insight_id = m.insight_id"
    " join corpus.entities e on e.entity_id = m.entity_id"
    " join corpus.content_items c on c.item_id = m.item_id"
    " left join corpus.item_nodes n on n.item_id = m.item_id and n.entity_id = m.entity_id"
    " left join corpus.embeddings iv on iv.kind = 'insight' and iv.object_id = i.natural_id"
    " and iv.model = :model"
    " left join corpus.embeddings tv on tv.kind = 'kg_topic'"
    " and tv.object_id = c.natural_id || '#' || e.natural_id and tv.model = :model"
    " where m.kind = 'ABOUT' and m.insight_id in :ids order by m.insight_id, m.entity_id"
).bindparams(bindparam("ids", expanding=True))


def _unit(vector: Sequence[float]) -> "np.ndarray[Any, Any]":
    v = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def cosine(insight_vector: Sequence[float], topic_vector: Sequence[float]) -> float:
    """The cosine of one pair: the dot of the two normalised float32 vectors. The one function
    apply and verify both score by, so a pair's stored value is the same whatever else is
    ranked with it (a matmul over a varying number of topics rounds differently per shape).
    """
    return float(np.dot(_unit(insight_vector), _unit(topic_vector)))


def rank_about(
    insight_vector: Sequence[float],
    topics: Sequence[Tuple[Any, Sequence[float]]],
    *,
    top_k: int = TOP_K,
    floor: float = FLOOR,
) -> List[Tuple[Any, float]]:
    """``rank_about_edges``' rule for one insight, over given vectors: ``(topic, cosine)`` for the
    best ``top_k`` topics at ``floor`` or more, best first, a tie in the order listed. Common
    normalises the encoder's output and takes one float32 matmul (about_edges.py:114-127); this
    normalises the stored vectors the same way and takes a dot per pair (:func:`cosine`), which
    differs from Common's by float32 rounding only."""
    scored = [(t, c) for t, c in ((t, cosine(insight_vector, v)) for t, v in topics) if c >= floor]
    scored.sort(key=lambda p: p[1], reverse=True)
    return scored[:top_k]


def _insights(conn: Connection, model: str) -> Iterator[Tuple[int, List[Any]]]:
    """Each insight with ABOUT edges and its edges' rows, ``_CHUNK`` insights at a time."""
    ids = list(conn.execute(_IDS).scalars())
    for start in range(0, len(ids), _CHUNK):
        rows = conn.execute(_EDGES, {"model": model, "ids": ids[start : start + _CHUNK]}).all()
        by: Dict[int, List[Any]] = {}
        for r in rows:
            by.setdefault(r.insight_id, []).append(r)
        yield from by.items()


def _topic_current(edge: Any) -> bool:
    """Whether the edge's stored ``kg_topic`` vector is of the item node's text now: its
    ``text_hash`` is the hash of ``kg_topic_embed_text`` of the node's properties, as the index
    writes it (``search/indexer.py``, ``db/embeddings.py``)."""
    props = edge.nprops if isinstance(edge.nprops, dict) else {}
    topic_text = kg_topic_embed_text(props)
    return edge.tvec is not None and bool(topic_text) and edge.thash == text_hash(topic_text or "")


def _insight_current(edge: Any) -> bool:
    """Whether the insight's stored vector is of its text now: the index embeds
    ``insights.text`` stripped, and none for an empty one."""
    insight_text = (edge.itext or "").strip()
    return edge.ivec is not None and bool(insight_text) and edge.ihash == text_hash(insight_text)


def _unscorable(edges: List[Any]) -> str:
    """``''`` when the insight's vector and every edge's topic vector are stored and of the text
    now, else what is missing: ``'no_vector'`` or ``'topic_vector_missing'``. A vector of an
    older text counts as missing."""
    if not _insight_current(edges[0]):
        return "no_vector"
    if not all(_topic_current(e) for e in edges):
        return "topic_vector_missing"
    return ""


def _same(stored: Any, cosine: float) -> bool:
    # The column is a REAL: compare as float32.
    return stored is not None and bool(np.float32(stored) == np.float32(cosine))


class AboutEdgesRankedMigration(RowMigration):
    """0096: ABOUT edges ranked by the stored vectors' cosine, best 2 at the floor."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 onwards.
    to_version = "2.8.46"
    description = "Keep each insight's best 2 ABOUT edges at cosine 0.25 or more, scored"
    model = DEFAULT_EMBEDDING_MODEL

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Delete the edges outside the best 2 at the floor, set the kept edges' confidence to
        their cosine; one receipt per edge changed."""
        counts = {
            "insights": 0,
            "ranked": 0,
            "no_vector": 0,
            "topic_vector_missing": 0,
            "kept": 0,
            "deleted": 0,
            "confidence_set": 0,
            "emptied": 0,
        }
        items: set[int] = set()
        for insight_id, edges in _insights(ctx.conn, self.model):
            counts["insights"] += 1
            missing = _unscorable(edges)
            if missing:
                counts[missing] += 1
                continue
            counts["ranked"] += 1
            keep = dict(rank_about(edges[0].ivec, [(e.entity_id, e.tvec) for e in edges]))
            if not keep:
                counts["emptied"] += 1
            for e in edges:
                key = {
                    "insight_id": insight_id,
                    "kind": "ABOUT",
                    "entity_id": e.entity_id,
                }
                if e.entity_id not in keep:
                    if ctx.rows.delete("insight_mentions", key):
                        counts["deleted"] += 1
                        items.add(e.item_id)
                    continue
                counts["kept"] += 1
                if _same(e.confidence, keep[e.entity_id]):
                    continue
                if ctx.rows.update("insight_mentions", key, {"confidence": keep[e.entity_id]}):
                    counts["confidence_set"] += 1
                    items.add(e.item_id)
        return RowResult(
            item_ids=items,
            message=(
                f"{counts['ranked']} insight(s) ranked: {counts['deleted']} ABOUT edge(s) deleted,"
                f" {counts['confidence_set']} confidence(s) set, {counts['emptied']} insight(s)"
                f" left with none; {counts['no_vector']} without a vector and"
                f" {counts['topic_vector_missing']} with a topic vector missing left as they are"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """Every insight whose vectors are stored keeps at most 2 edges, none under the floor,
        each with its cosine as confidence."""
        many: List[int] = []
        low: List[int] = []
        wrong: List[int] = []
        for insight_id, edges in _insights(conn, self.model):
            if _unscorable(edges):
                continue
            if len(edges) > TOP_K:
                many.append(insight_id)
            cosines = {e.entity_id: cosine(e.ivec, e.tvec) for e in edges}
            if any(c < FLOOR for c in cosines.values()):
                low.append(insight_id)
            if any(not _same(e.confidence, cosines[e.entity_id]) for e in edges):
                wrong.append(insight_id)
        if many or low or wrong:
            return False, (
                f"{len(many)} insight(s) keep more than 2 ABOUT edges, e.g. {many[:5]};"
                f" {len(low)} keep one under the floor, e.g. {low[:5]};"
                f" {len(wrong)} have an edge whose confidence is not its cosine, e.g. {wrong[:5]}"
            )
        return (
            True,
            "every scorable insight keeps its best 2 ABOUT edges at the floor, scored",
        )
