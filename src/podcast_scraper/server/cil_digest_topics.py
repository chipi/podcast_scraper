"""CIL topic pills for digest and library."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from podcast_scraper.db.intents import TOPIC_PILL_CAP
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.corpus_catalog import CatalogEpisodeRow
from podcast_scraper.server.schemas import CilDigestTopicPill

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TopicClusterIndex:
    """What the readers pass through for the topic clusters. The pills and the library filter are
    ``intents.item_topic_pills``' rule, which joins the published build's themes itself, so the
    index holds nothing."""

    @classmethod
    def empty(cls) -> TopicClusterIndex:
        """Return the index."""
        return cls()


def load_topic_cluster_index(corpus_root: Path) -> TopicClusterIndex:
    """The topic-cluster index: empty, as the rows rule joins the themes itself (see
    :class:`TopicClusterIndex`)."""
    return TopicClusterIndex.empty()


_CLUSTERED_NS = "cil_clustered_items_rows"


def _pills_from_rows(item_ids: Sequence[int]) -> dict[int, list[CilDigestTopicPill]]:
    """``intents.item_topic_pills`` for these items, in batches of the intent's key cap."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    keys = list(dict.fromkeys(item_ids))
    out: dict[int, list[CilDigestTopicPill]] = {}
    with read_connection(corpus_ro_engine()) as conn:
        for start in range(0, len(keys), intents.MAX_KEYS):
            found = intents.item_topic_pills(
                conn, keys[start : start + intents.MAX_KEYS], cap=TOPIC_PILL_CAP
            )
            for item_id, pills in found.items():
                out[item_id] = [CilDigestTopicPill(**p) for p in pills]
    return out


def cil_digest_topics_for_rows(
    corpus_root: Path,
    rows: Sequence[CatalogEpisodeRow],
    index: TopicClusterIndex | None,
) -> list[list[CilDigestTopicPill]]:
    """Each row's pills, in ``rows``' order: ``intents.item_topic_pills``' rule for all of them at
    once (the operator's decision, 2026-11-30: an episode's topics have one answer); ``index`` is
    not read."""
    found = _pills_from_rows([r.item_id for r in rows if r.item_id is not None])
    return [found.get(r.item_id, []) if r.item_id is not None else [] for r in rows]


def build_cil_digest_topics_for_row(
    corpus_root: Path,
    row: CatalogEpisodeRow,
    index: TopicClusterIndex | None,
) -> list[CilDigestTopicPill]:
    """The capped CIL topic pills of one catalog row (:func:`cil_digest_topics_for_rows`)."""
    return cil_digest_topics_for_rows(corpus_root, [row], index)[0]


def row_has_cluster_topic(pills: Sequence[CilDigestTopicPill]) -> bool:
    """True when any pill marks corpus topic-cluster membership for this row."""
    return any(p.in_topic_cluster for p in pills)


def row_matches_library_topic_cluster_filter(
    corpus_root: Path,
    row: CatalogEpisodeRow,
    index: TopicClusterIndex | None,
    *,
    viewer: Viewer,
) -> bool:
    """Library episode-list filter: the item has a topic in a cluster by
    ``intents.item_topic_pills``' rule (``intents.items_with_cluster_topic``, every item at once
    per catalog token), the same predicate as its pills.
    """
    return row.item_id is not None and row.item_id in _clustered_items_from_rows(viewer=viewer)


def _clustered_items_from_rows(*, viewer: Viewer) -> frozenset[int]:
    from podcast_scraper import perf_cache
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.catalog_cache import catalog_token

    def compute() -> frozenset[int]:
        with read_connection(corpus_ro_engine()) as conn:
            return frozenset(intents.items_with_cluster_topic(conn, viewer=viewer))

    found: frozenset[int] = perf_cache.get_or_compute(
        _CLUSTERED_NS, viewer.value, catalog_token(), compute
    )
    return found
