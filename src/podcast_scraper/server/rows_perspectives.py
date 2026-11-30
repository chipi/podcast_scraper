"""Served from rows, what speakers said about a set of topics (``relational_view``'s topic and
grouping perspectives), built from ``intents.topic_insights`` instead of the insight stage's walk
over every episode's GI, bridge and KG files.

The groups are what ``closelistening_common.stages.insight_stage.perspectives.speaker_perspectives``
returns: one per speaker (the quote's canonical person, so a joined person is one), most insights
first, each with ``person_id``, ``person_name`` (the canonical's shown label), ``insight_count``,
``episode_count`` and ``insights`` as :class:`AppInsight`, ranked by salience. As there, an insight
is attributed to the speaker of its first supporting quote, an insight with none is dropped, and
an unresolved diarization voice is no perspective.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set

from sqlalchemy.engine import Connection

from podcast_scraper.graph_id_utils import is_unresolved_speaker_placeholder
from podcast_scraper.server.corpus_catalog import CatalogEpisodeRow
from podcast_scraper.server.schemas import AppInsight, AppQuote


def _app_insight(row: Dict[str, Any], slug: Optional[str]) -> AppInsight:
    first = row["quotes"][0]
    text = first.get("text")
    start, end = first.get("start_ms"), first.get("end_ms")
    return AppInsight(
        id=str(row["natural_id"]),
        text=str(row.get("text") or ""),
        grounded=True,
        insight_type=row.get("type") or None,
        confidence=row.get("confidence"),
        position_hint=None if row.get("position_hint") is None else str(row["position_hint"]),
        salience=row.get("salience"),
        rank=row.get("rank"),
        routing_tag=row.get("routing_tag"),
        tier=row.get("tier"),
        episode_slug=slug,
        start_ms=start if isinstance(start, int) else None,
        quotes=(
            [
                AppQuote(
                    text=text,
                    speaker=None,
                    start_ms=start if isinstance(start, int) else None,
                    end_ms=end if isinstance(end, int) else None,
                )
            ]
            if isinstance(text, str) and text.strip()
            else []
        ),
        translated_from=first.get("translated_from") or None,
    )


def topic_perspectives(
    conn: Connection,
    topic_ids: Sequence[str],
    catalog: Sequence[CatalogEpisodeRow],
    *,
    keep_episode_ids: Optional[Set[str]] = None,
    slug_by_episode: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """The groups of speakers for the topics (written ids; each resolves to its canonical group),
    over the insights of ``catalog``'s items. ``keep_episode_ids`` (scope=mine) keeps those
    episodes only; ``slug_by_episode`` gives each insight its source episode's slug."""
    from podcast_scraper.db import intents

    wanted = sorted({t for t in topic_ids if isinstance(t, str) and t.strip()})
    if not wanted:
        return []
    by_item = {r.item_id: r for r in catalog if r.item_id is not None}
    found: List[Dict[str, Any]] = []
    for start in range(0, len(wanted), intents.MAX_KEYS):
        found.extend(intents.topic_insights(conn, wanted[start : start + intents.MAX_KEYS]))
    seen: Set[str] = set()
    by_person: Dict[str, Dict[str, Any]] = {}
    for row in found:
        if row["natural_id"] in seen:
            continue
        item = by_item.get(row["item_id"])
        if item is None or not row["quotes"]:
            continue
        if keep_episode_ids is not None and item.episode_id not in keep_episode_ids:
            continue
        speaker = row["quotes"][0].get("speaker_natural_id")
        if not speaker:
            continue
        seen.add(row["natural_id"])
        entry = by_person.setdefault(
            speaker, {"name": row["quotes"][0].get("speaker"), "insights": [], "episodes": set()}
        )
        slug = (slug_by_episode or {}).get(str(item.episode_id)) if item.episode_id else None
        entry["insights"].append(_app_insight(row, slug))
        entry["episodes"].add(row["item_id"])
    groups: List[Dict[str, Any]] = [
        {
            "person_id": person,
            "person_name": data["name"] or person.split(":", 1)[-1],
            "insight_count": len(data["insights"]),
            "episode_count": len(data["episodes"]),
            "insights": sorted(data["insights"], key=_display_order),
        }
        for person, data in by_person.items()
        if not is_unresolved_speaker_placeholder(person, data["name"])
    ]
    groups.sort(key=lambda g: (-g["insight_count"], g["person_id"]))
    return groups


def _display_order(insight: AppInsight) -> Any:
    """Salience descending, then position, then id: the order the insight stage ranks a speaker's
    takes in (``topics_perspectives``), which its display ranking (salience descending, stable)
    keeps."""
    try:
        hint = float(insight.position_hint) if insight.position_hint is not None else 0.0
    except ValueError:
        hint = 0.0
    return (-(insight.salience or 0.0), hint, insight.id)
