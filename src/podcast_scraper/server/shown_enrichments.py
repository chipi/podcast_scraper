"""Enrichment outputs as a reader may see them: only the insights the episode view shows.

The enrichers read every current insight, grounded or not and with a quote or not (plan row 31),
and some outputs name insights by id. Served as stored, those ids reach a reader that the
episode view would never show them: 88 entries of ``insight_density`` and of
``insight_sentiment`` on 43 items of rhx_clone_rebuild4 for the public view (batch 4 item 71).
Each output is filtered here, at serving, by the episode view's rule
(:func:`~podcast_scraper.search.corpus_search.shown_insight_ids_among`).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from podcast_scraper.db.viewer import Viewer

#: Per-item outputs that list insights: the list's key, and the field ``counts`` tallies. On
#: rhx_clone_rebuild4 ``counts`` and ``total_insights`` are exactly the list's tally in all 7,916
#: outputs, so they are counted again from what is kept.
EPISODE_INSIGHT_LISTS = {
    "insight_density": ("insight_segments", "segment"),
    "insight_sentiment": ("insights", "label"),
}


def shown_pairs(pairs: list[dict[str, Any]], root: Path, *, viewer: Viewer) -> list[dict[str, Any]]:
    """The consensus pairs whose two insights the episode view shows: the enricher pairs every
    insight, and a pair carries its insights' ids and text (the operator's 2026-12-01 rule)."""
    if not pairs:
        return pairs
    from podcast_scraper.search import corpus_search

    shown = corpus_search.shown_insight_ids_among(
        root, [p.get(k) for p in pairs for k in ("insight_a_id", "insight_b_id")], viewer=viewer
    )
    return [p for p in pairs if p.get("insight_a_id") in shown and p.get("insight_b_id") in shown]


def shown_corpus_envelope(
    root: Path, enricher_id: str, envelope: dict[str, Any], *, viewer: Viewer
) -> dict[str, Any]:
    """``envelope`` less every ``topic_consensus`` pair naming an insight not shown."""
    data = envelope.get("data") if isinstance(envelope, dict) else None
    if enricher_id != "topic_consensus" or not isinstance(data, dict):
        return envelope
    pairs = data.get("consensus")
    if not isinstance(pairs, list):
        return envelope
    kept = shown_pairs(pairs, root, viewer=viewer)
    if len(kept) == len(pairs):
        return envelope
    return {**envelope, "data": {**data, "consensus": kept}}


def shown_episode_envelope(
    root: Path, enricher_id: str, envelope: dict[str, Any], *, viewer: Viewer
) -> dict[str, Any]:
    """``envelope`` with only the insights the episode view shows, its ``counts`` and
    ``total_insights`` counted from them (:data:`EPISODE_INSIGHT_LISTS`)."""
    listed = EPISODE_INSIGHT_LISTS.get(enricher_id)
    data = envelope.get("data") if isinstance(envelope, dict) else None
    if listed is None or not isinstance(data, dict):
        return envelope
    key, tallied = listed
    entries = data.get(key)
    if not isinstance(entries, list) or not entries:
        return envelope
    from podcast_scraper.search import corpus_search

    shown = corpus_search.shown_insight_ids_among(
        root, [e.get("insight_id") for e in entries if isinstance(e, dict)], viewer=viewer
    )
    kept = [e for e in entries if isinstance(e, dict) and e.get("insight_id") in shown]
    if len(kept) == len(entries):
        return envelope
    tally = Counter(e.get(tallied) for e in kept)
    stored = data.get("counts")
    if not isinstance(stored, dict):
        stored = {}
    counts = {k: tally.get(k, 0) for k in stored}
    counts.update({k: n for k, n in tally.items() if k not in counts})
    return {
        **envelope,
        "data": {**data, key: kept, "counts": counts, "total_insights": len(kept)},
    }
