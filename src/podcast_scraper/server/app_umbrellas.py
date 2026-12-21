"""Umbrella subjects: on so much of the corpus they say nothing about any one thing (#1669).

A topic on nearly every episode — the "lifelong learning" a corpus generator once stamped on all
of them, or a real corpus's equivalent — says nothing about what any episode, show or week is
about, yet it wins every ranking by count: Home's week, a show's topics, "Also about", the
interests picker. The same holds for a theme or storyline whose member topics together reach
nearly every episode. These are listed once here, per corpus version, and every list of what
something is about leaves them out (operator 2026-10-12).

One threshold for the whole app: ``UMBRELLA_TOPIC_SHARE``, the one "Mine" and short listens
already use, so the three cannot disagree about what an umbrella is. Real data has none (prod,
read 2026-10-12: the most common topic is on 1.0% of 3,528 episodes, the widest theme 2.6%), so
this is a guard, not a filter that changes what listeners see today.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

from podcast_scraper import perf_cache
from podcast_scraper.db import intents
from podcast_scraper.db.intents import UMBRELLA_MIN_ITEMS, UMBRELLA_SHARE
from podcast_scraper.server.catalog_cache import cached_catalog

#: A followed interest, or a listed subject, reaching at least this share of episodes is an
#: umbrella. The data layer's constant (``intents.UMBRELLA_SHARE``, D4.2), re-exported by
#: ``app_user_corpus`` for "Mine" (#1669).
UMBRELLA_TOPIC_SHARE = UMBRELLA_SHARE
#: Below this many episodes a share says too little: in a 5-episode corpus a topic on all 5 is
#: what the corpus is about, not an umbrella (``intents.UMBRELLA_MIN_ITEMS``).
UMBRELLA_MIN_EPISODES = UMBRELLA_MIN_ITEMS

logger = logging.getLogger(__name__)

_CORPUS_EPISODE_TOPICS_NS = "corpus_episode_topics"
_UMBRELLA_NS = "umbrella_tokens"


def corpus_episode_topics(root: Path) -> list[frozenset[str]]:
    """Every corpus episode's topic ids, one set per episode with a KG.

    The reach of a THEME or STORYLINE — episodes touching ANY of its topics — is a union, so it
    cannot be summed from per-topic counts. One pass over the episode KGs, cached per corpus
    version like the catalog. Shared by the show page's distinctiveness and the umbrella guard.
    """
    from podcast_scraper.db.settings import corpus_served_from_rows
    from podcast_scraper.db.viewer import Viewer
    from podcast_scraper.enrichment.enrichers._loaders import nodes_of_type
    from podcast_scraper.server.feed_signals import _read_kg_artifact
    from podcast_scraper.server.kg_index import served_kg_nodes

    def build() -> list[frozenset[str]]:
        # Served from rows, an episode's nodes are its item_nodes rows: the same Topic nodes the
        # file holds, with no filler filter, as the file path here has none (the index filters
        # filler through entities_from_kg).
        # The umbrella reach is one answer for everyone (RFC-138 §4): the public view.
        by_item = served_kg_nodes(viewer=Viewer.PUBLIC) if corpus_served_from_rows() else None
        out: list[frozenset[str]] = []
        for r in cached_catalog(root, viewer=Viewer.PUBLIC):
            if by_item is not None:
                if not r.has_kg or r.item_id is None:
                    continue
                art: Any = {"nodes": by_item.get(r.item_id, [])}
            elif not r.has_kg or not r.kg_relative_path:
                continue
            else:
                art = _read_kg_artifact(str(root), r.kg_relative_path)
            if art is None:
                continue
            out.append(
                frozenset(str(n.get("id")) for n in nodes_of_type(art, "Topic") if n.get("id"))
            )
        return out

    result: list[frozenset[str]] = perf_cache.get_or_compute(
        _CORPUS_EPISODE_TOPICS_NS, str(root), perf_cache.corpus_mtime(root), build, stale_ok=True
    )
    return result


def _canonical_topics() -> dict[str, str]:
    """``{written topic id: canonical id}`` when served from rows, else ``{}`` (the files hold one
    id per topic as written)."""
    from podcast_scraper.db.settings import corpus_served_from_rows
    from podcast_scraper.server.kg_index import served_entity_id_map

    return served_entity_id_map(("topic",)) if corpus_served_from_rows() else {}


def _umbrella_topics_from_rows() -> frozenset[str]:
    """The umbrella topics' written ids, from the data layer's one rule (``intents.umbrella``)
    over the ``corpus_ro`` engine."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        return frozenset(intents.umbrella_natural_ids(conn))


def _groups_from_rows() -> dict[str, list[str]]:
    """The published build's themes and storylines, each to its members' topic ids
    (``groupings_rows.cluster_members``)."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.search.groupings_rows import cluster_members

    with read_connection(corpus_ro_engine()) as conn:
        return cluster_members(conn, ("theme", "storyline"))


def umbrella_tokens(root: Path) -> frozenset[str]:
    """The topics, themes (``tc:``) and storylines (``thc:``) on at least ``UMBRELLA_TOPIC_SHARE``
    of the corpus's episodes; empty below ``UMBRELLA_MIN_EPISODES``. A group's reach is the union
    of its members' episodes. Served from rows the topics are ``intents.umbrella``'s (one
    implementation of the rule), listed under their canonical id and every written id of it,
    which the surfaces that still hold written ids compare against; themes and storylines (the
    published build's, :func:`_groups_from_rows`) are still counted here, over the catalog's
    episodes, until the Player's recompute is retired (plan row 18). Never raises: a guard that
    fails must not take a page down, so a failure is logged at WARNING with its exception and the
    guard is empty (the files path reads ``corpus_ro`` too when served from rows, so it is no
    fallback for it)."""

    def build() -> frozenset[str]:
        from podcast_scraper.db.settings import corpus_served_from_rows
        from podcast_scraper.search.groupings import storyline_map_by_topic, theme_map_by_topic

        from_rows = corpus_served_from_rows()
        canonical = _canonical_topics()
        episodes = [
            frozenset(canonical.get(t, t) for t in ep) for ep in corpus_episode_topics(root)
        ]
        out: set[str] = set(_umbrella_topics_from_rows()) if from_rows else set()
        if len(episodes) < UMBRELLA_MIN_EPISODES:
            return frozenset(out)
        ceiling = UMBRELLA_TOPIC_SHARE * len(episodes)
        if not from_rows:
            df: Counter[str] = Counter()
            for topics in episodes:
                df.update(topics)
            out = {t for t, n in df.items() if n >= ceiling}
        members: dict[str, set[str]] = {}
        if from_rows:
            for group, tids in _groups_from_rows().items():
                members[group] = {canonical.get(t, t) for t in tids}
        else:
            for tid, info in theme_map_by_topic(root).items():
                members.setdefault(str(info.get("cluster_id") or ""), set()).add(
                    canonical.get(tid, tid)
                )
            for tid, info in storyline_map_by_topic(root).items():
                members.setdefault(str(info.get("storyline_id") or ""), set()).add(
                    canonical.get(tid, tid)
                )
        for group, member_ids in members.items():
            if group and sum(1 for ep in episodes if ep & member_ids) >= ceiling:
                out.add(group)
        return frozenset(out)

    try:
        result: frozenset[str] = perf_cache.get_or_compute(
            _UMBRELLA_NS, str(root), perf_cache.corpus_mtime(root), build, stale_ok=True
        )
        return result
    except Exception:  # noqa: BLE001 — a guard must not take a page down
        logger.warning("umbrella guard unavailable; no topic is left out", exc_info=True)
        return frozenset()
