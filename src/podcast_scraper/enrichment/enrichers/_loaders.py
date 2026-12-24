"""Shared artifact-loading helpers for deterministic enrichers.

The chunk-2 enrichers all read some combination of GI, KG, and bridge
JSON. This module isolates the read/parse logic so enricher bodies stay
focused on the algorithm.

All helpers tolerate missing files (return ``{}`` / empty list) — the
``BadInputError`` non-retryable path is reserved for the case where the
required input is *expected* but malformed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from podcast_scraper.enrichment.protocol import EpisodeArtifactBundle
from podcast_scraper.graph_id_utils import (  # noqa: F401 — re-exported for its callers
    is_bare_speaker_label,
    is_scoped_placeholder_person_id,
    is_unresolved_speaker_placeholder,
)
from podcast_scraper.grounded_insights_view import gi_read_view
from podcast_scraper.kg.read_view import kg_read_view


def _read_json(path: Path | None) -> dict[str, Any]:
    """Read a JSON file; return ``{}`` when absent or unparsable."""
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def load_kg(bundle: EpisodeArtifactBundle) -> dict[str, Any]:
    """Load the episode KG (or ``{}`` when missing); from rows for a bundle with an item id."""
    if bundle.item_id is not None:
        from podcast_scraper.enrichment import rows_inputs

        return kg_read_view(rows_inputs.enricher_kg(bundle.item_id))
    return kg_read_view(_read_json(bundle.kg_path))


def load_gi(bundle: EpisodeArtifactBundle) -> dict[str, Any]:
    """Load the episode GI (or ``{}`` when missing); from rows for a bundle with an item id."""
    if bundle.item_id is not None:
        from podcast_scraper.enrichment import rows_inputs

        return gi_read_view(rows_inputs.enricher_gi(bundle.item_id))
    return gi_read_view(_read_json(bundle.gi_path))


def load_bridge(bundle: EpisodeArtifactBundle) -> dict[str, Any]:
    """Load the episode bridge (or ``{}`` when missing); from rows for a bundle with an item id."""
    if bundle.item_id is not None:
        from podcast_scraper.enrichment import rows_inputs

        return rows_inputs.bridge_doc(bundle.item_id)
    return _read_json(bundle.bridge_path)


def load_metadata(bundle: EpisodeArtifactBundle) -> dict[str, Any]:
    """Load the episode metadata JSON (or ``{}`` when missing); from rows, for a bundle with an
    item id, only what an enricher reads (``rows_inputs.metadata_doc``)."""
    if bundle.item_id is not None:
        from podcast_scraper.enrichment import rows_inputs

        return rows_inputs.metadata_doc(bundle.item_id)
    return _read_json(bundle.metadata_path)


def nodes_of_type(art: dict[str, Any], node_type: str) -> list[dict[str, Any]]:
    """Filter ``art["nodes"]`` to the given node type."""
    nodes = art.get("nodes") or []
    if not isinstance(nodes, list):
        return []
    return [n for n in nodes if isinstance(n, dict) and n.get("type") == node_type]


def topic_nodes(art: dict[str, Any]) -> list[dict[str, Any]]:
    """``Topic`` nodes with conversational filler removed (2026-09-03).

    Every corpus enricher that reads Topics goes through here, because a Topic node does not stay
    a node: it becomes a theme-cluster member, a co-occurrence pair, a trending chip, and a
    followable interest. Boilerplate that reaches this layer is offered to a listener as a
    storyline — measured on ``viewer-validation-corpus/v3``, 4 of its 13 distinct topics are
    filler (``welcome-back-to``, ``great-to-be-back``, ``excited-for-this-one``, ``without-the``).

    Filtering at READ time rather than at extraction is deliberate: it applies to corpora that
    were already extracted, needing a re-enrich (seconds) rather than a GI re-run over every
    episode.

    CORRECTION: an earlier version of this docstring claimed "``kg.filters`` also guards
    extraction so newly built KGs are clean at source". It does not — ``kg/pipeline.py`` applies
    only ``normalize_topic_labels``, which by its own account cannot catch filler ("welcome back"
    is an ordinary two-token label by its rules). Filler is still WRITTEN into new KGs; it is
    filtered on the way out, at the two read chokepoints:

    * this one, for every corpus enricher, and
    * ``server.kg_view.entities_from_kg`` + ``server.feed_signals._accumulate_kg_entities``,
      for the episode chips, followable interests, discover ranking, show top-topics and the
      #1932 connectivity metric.

    NOT EVERY CONSUMER FILTERS (measured 2026-09-28, #2164). ``kg.corpus.topic_cooccurrence``
    reads ``art["nodes"]`` directly for ``type == "Topic"`` and applies no predicate, so filler and
    sentence-shaped propositions DO become co-occurrence pairs — and co-occurrence feeds trending
    and the theme clusters above it. "Filtered on the way out" is therefore true of the chokepoints
    named above and false of the corpus analytics beside them. Do not read this docstring as a
    guarantee that a node reaching disk is harmless; 830 sentence-shaped topic nodes on prod were
    pairing there. The fix is upstream — ADR-156 stops them being written at all.

    Both must stay in step. Filtering one and not the other is worse than filtering neither: it
    renders a tappable topic chip whose entity card is guaranteed empty, because the card reads
    the filtered artifacts. There is a test asserting the two agree.

    Conservative — see :func:`podcast_scraper.kg.filters.is_filler_topic`. A label it is unsure
    about is kept.
    """
    return partition_topic_nodes(art)[0]


def partition_topic_nodes(art: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(kept, dropped)`` Topic nodes — the same filter as :func:`topic_nodes`, but countable.

    Silence is the failure mode this exists to prevent. A guard that removes topics without saying
    so turns "the extractor produced 32 propositions and none of them were topics" into "no topics
    in window", which reads as missing input rather than as a policy decision, and sends whoever
    debugs it to the wrong layer entirely. Measured on a real DGX pipeline run: 32 of 32 extracted
    topics were truncated propositions, so every corpus enricher would have reported an empty
    artifact with no indication why.

    Callers put the dropped COUNT in their payload and, when it accounts for everything they had,
    in ``partial_reason`` — the #1208 no-silent-fail contract.
    """
    from podcast_scraper.kg.filters import is_filler_topic, topic_evidence_slug

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for n in nodes_of_type(art, "Topic"):
        target = dropped if is_filler_topic(node_label(n), topic_evidence_slug(n)) else kept
        target.append(n)
    return kept, dropped


def edges_of_type(art: dict[str, Any], edge_type: str) -> list[dict[str, Any]]:
    """Filter ``art["edges"]`` to the given edge type."""
    edges = art.get("edges") or []
    if not isinstance(edges, list):
        return []
    return [e for e in edges if isinstance(e, dict) and e.get("type") == edge_type]


def node_label(node: dict[str, Any]) -> str:
    """Best-effort label for a node — `properties.label` or `properties.name` or `id`."""
    props = node.get("properties") or {}
    label = props.get("label") or props.get("name") or node.get("id")
    return str(label) if label else ""


def publish_date(art: dict[str, Any]) -> str | None:
    """Extract the episode publish date from a KG/GI artifact.

    Looks at the Episode node's ``properties.publish_date`` (KG 2.x, GI) or the ContentItem
    node's ``properties.published_at`` (KG 3.0), an ISO-8601 timestamp: the first node of either
    that carries one. Returns ``None`` when unavailable.
    """
    for node in art.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        props = node.get("properties") or {}
        if node.get("type") == "Episode":
            date = props.get("publish_date")
        elif node.get("type") == "ContentItem":
            date = props.get("published_at")
        else:
            continue
        if isinstance(date, str) and date:
            return date
    return None


def is_surfaceable_insight(node: dict[str, Any]) -> bool:
    """False when GI marked an insight unsurfaceable — its speaker is not a named person.

    An unattributed STANCE is not a stance: nobody holds it, nobody can disagree with it. GI sets
    ``surfaceable: False`` when the speaking voice is an advertisement, a person we failed to name,
    or the vox-pop of a narrated piece that nobody names.

    Enrichers that feed a SURFACE must honour it. ``insight_sentiment`` is the colour layer for the
    **per-person position arc** — and an unsurfaceable insight has no person. ``insight_density``
    feeds a timeline the user actually looks at, so counting insights they will never see inflates
    it: on Planet Money and The Daily the tape is 36-40% of the episode.

    Corpus-scope / CONNECT enrichers (topic co-occurrence, theme clusters) are free to keep them —
    a fact is still a fact, and a story thread never needed a speaker.
    """
    props = node.get("properties")
    if not isinstance(props, dict):
        return True
    return props.get("surfaceable") is not False


def episode_duration_seconds(meta: dict[str, Any]) -> float:
    """Pull duration from metadata.json — top-level or ``episode.``-nested.

    The metadata writer puts ``duration_seconds`` under ``episode.``;
    some legacy fixtures + the chunk-1 enricher contract assume it's
    top-level. Both shapes accepted, ``0.0`` when neither carries it.
    """
    for source in (meta, meta.get("episode") if isinstance(meta.get("episode"), dict) else {}):
        if not isinstance(source, dict):
            continue
        raw = source.get("duration_seconds")
        if isinstance(raw, (int, float)) and raw > 0:
            return float(raw)
    return 0.0


__all__ = [
    "edges_of_type",
    "episode_duration_seconds",
    "is_unresolved_speaker_placeholder",
    "load_bridge",
    "load_gi",
    "load_kg",
    "load_metadata",
    "node_label",
    "nodes_of_type",
    "publish_date",
]
