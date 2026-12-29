"""CIL topic pills for digest and library, served from rows (``intents.item_topic_pills``)."""

from __future__ import annotations

from typing import Sequence

from podcast_scraper.db.intents import TOPIC_PILL_CAP
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import groupings
from podcast_scraper.server.corpus_catalog import CatalogEpisodeRow
from podcast_scraper.server.schemas import CilDigestTopicPill

_CLUSTERED_NS = "cil_clustered_items_rows"


def _pills_from_rows(item_ids: Sequence[int]) -> dict[int, list[CilDigestTopicPill]]:
    """``intents.item_topic_pills`` for these items, in batches of the intent's key cap; clustered
    only while an installed extension provides themes (ADR-168 decision 1)."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    keys = list(dict.fromkeys(item_ids))
    themes = groupings.available()
    out: dict[int, list[CilDigestTopicPill]] = {}
    with read_connection(corpus_ro_engine()) as conn:
        for start in range(0, len(keys), intents.MAX_KEYS):
            found = intents.item_topic_pills(
                conn, keys[start : start + intents.MAX_KEYS], cap=TOPIC_PILL_CAP, themes=themes
            )
            for item_id, pills in found.items():
                out[item_id] = [CilDigestTopicPill(**p) for p in pills]
    return out


def cil_digest_topics_for_rows(rows: Sequence[CatalogEpisodeRow]) -> list[list[CilDigestTopicPill]]:
    """Each row's pills, in ``rows``' order: ``intents.item_topic_pills``' rule for all of them at
    once (the operator's decision, 2026-11-30: an episode's topics have one answer)."""
    found = _pills_from_rows([r.item_id for r in rows if r.item_id is not None])
    return [found.get(r.item_id, []) if r.item_id is not None else [] for r in rows]


def build_cil_digest_topics_for_row(row: CatalogEpisodeRow) -> list[CilDigestTopicPill]:
    """Capped CIL topic pills for one catalog row (:func:`cil_digest_topics_for_rows`)."""
    return cil_digest_topics_for_rows([row])[0]


def row_has_cluster_topic(pills: Sequence[CilDigestTopicPill]) -> bool:
    """True when any pill marks corpus topic-cluster membership for this row."""
    return any(p.in_topic_cluster for p in pills)


def row_matches_library_topic_cluster_filter(row: CatalogEpisodeRow, *, viewer: Viewer) -> bool:
    """Library episode-list filter: the item has a topic in a cluster by
    ``intents.item_topic_pills``' rule (``intents.items_with_cluster_topic``, every item at once per
    catalog token), the same predicate as its pills."""
    return row.item_id is not None and row.item_id in _clustered_items_from_rows(viewer=viewer)


def _clustered_items_from_rows(*, viewer: Viewer) -> frozenset[int]:
    from podcast_scraper import perf_cache
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.catalog_cache import catalog_token

    # Before the cache: a set built while an extension provided themes is not served after.
    if not groupings.available():
        return frozenset()

    def compute() -> frozenset[int]:
        with read_connection(corpus_ro_engine()) as conn:
            return frozenset(intents.items_with_cluster_topic(conn, viewer=viewer))

    found: frozenset[int] = perf_cache.get_or_compute(
        _CLUSTERED_NS, viewer.value, catalog_token(), compute
    )
    return found
