"""Corpus-scope enrichment envelopes, read and filtered for one entity (person or topic).

Shared by the consumer plane and the operator plane: the operator ``/api/corpus/entity-signals``
and the app's entity card read the same filtered projection, so it lives in the platform rather
than in either app (ADR-168).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from podcast_scraper import perf_cache, read_hooks
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.identity.display import person_display, spell_enrichment_people
from podcast_scraper.server.corpus_access import cached_json_artifact

#: Files in ``enrichments/`` that are run bookkeeping, not an enricher's envelope.
_SUMMARY_FILES = {"run_summary.json"}


def parse_envelope(path: Path) -> dict[str, Any] | None:
    """Parsed envelope dict for an OK enricher, or ``None`` (absent / unparsable / not OK)."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    if parsed.get("status") not in (None, "ok"):  # tolerate envelopes that omit status
        return None
    return parsed


# #1927 — grounding_rate is NOT here any more. It was per-Person and returned exactly 1.0 for all
# 689 people, because an insight is grounded exactly when a supporting quote exists and the quote
# carries the speaker: ungrounded insights have no speaker, so total == grounded for everyone.
# The metric is per-EPISODE now, so there is nothing to project onto a person card.
_PERSON_ENRICHERS = {"guest_coappearance", "topic_consensus"}
_TOPIC_ENRICHERS = {"temporal_velocity", "topic_cooccurrence_corpus"}
_ID_PREFIX_RE = re.compile(r"^(?:g:|k:|kg:)+")


_ENRICHER_SIGNALS_NS = "app_corpus_signals"


def read_corpus_signals(root: Path, wanted: set[str]) -> dict[str, Any]:
    """``{enricher_id: envelope data}`` for the *wanted* corpus enrichers that ran OK.

    Filename-first: the enrichment filename **is** the enricher id for every current enricher, so we
    skip the glob's non-wanted files *before* parsing them. That is the fix for the old behaviour of
    JSON-parsing the multi-MB ``topic_cooccurrence_corpus.json`` on a trending-topics request
    just to discard it — now only the wanted files are read. The envelope's ``enricher_id`` keys
    the result, so discovery semantics match the app's ``/corpus/enrichment``.
    """
    from podcast_scraper.db.settings import corpus_served_from_rows

    enrich_dir = root / "enrichments"
    out: dict[str, Any] = {}
    if corpus_served_from_rows():
        # No directory to list: each wanted envelope is reassembled from its rows.
        paths = [enrich_dir / f"{w}.json" for w in sorted(wanted)]
    elif not enrich_dir.is_dir():
        return out
    else:
        paths = sorted(enrich_dir.glob("*.json"))
    for path in paths:
        if path.name in _SUMMARY_FILES:
            continue
        if path.stem not in wanted:  # filename-first — do not parse files we would only discard
            continue
        # Through the per-file artifact cache, so an envelope another reader holds (momentum reads
        # temporal_velocity.json the same way) is one parsed copy, not two (40 MB each on a
        # 3,128-episode corpus, 2026-11-08). Shared: read-only, like every cached envelope.
        parsed = cached_json_artifact(root, f"enrichments/{path.name}")
        if parsed is None or parsed.get("status") not in (None, "ok"):
            continue
        if parsed.get("data") is None:
            continue
        enricher_id = str(parsed.get("enricher_id") or path.stem)
        if enricher_id in wanted:
            out[enricher_id] = parsed["data"]
    return out


def corpus_signals(root: Path, wanted: set[str]) -> dict[str, Any]:
    """:func:`read_corpus_signals`, cached by corpus mtime (bumps on ingest).

    Keyed by ``(root, wanted)`` so trending-topics and entity-signals keep separate warmed subsets;
    the parsed envelopes are held once per ingest instead of re-read+re-parsed on every request.
    """
    # root is the platform corpus (corpus_root_or_503) or a _resolve_corpus-validated ?path.
    # codeql[py/path-injection] -- root validated by corpus_root_or_503 / _resolve_corpus (Type 1).
    resolved_root = str(Path(root).resolve())
    key = f"{resolved_root}::{','.join(sorted(wanted))}"
    signals: dict[str, Any] = perf_cache.get_or_compute(
        _ENRICHER_SIGNALS_NS,
        key,
        perf_cache.corpus_mtime(root),
        lambda: read_corpus_signals(root, wanted),
    )
    return signals


_ID_FIELD = re.compile(r"(?:^|_)ids?$")
_NAME_FIELD = re.compile(r"(?:^|_)(?:label|name)$")


def _named_ids(node: Any, out: set[str]) -> set[str]:
    """Every id an enrichment output names: the strings under an ``id``, ``*_id`` or ``*_ids``
    key."""
    if isinstance(node, dict):
        for key, value in node.items():
            if _ID_FIELD.search(key) and isinstance(value, str):
                out.add(value)
            elif _ID_FIELD.search(key) and isinstance(value, list):
                out.update(v for v in value if isinstance(v, str))
            else:
                _named_ids(value, out)
    elif isinstance(node, list):
        for item in node:
            _named_ids(item, out)
    return out


def review_only_ids(root: Path, ids: set[str], *, viewer: Viewer) -> set[str]:
    """Of ``ids``, those only items ``viewer`` does not see carry: a show in review's own entities,
    insights and the clusters named for them (RFC-138 §3). An id no served item carries at all is
    not one of them. Empty for a viewer who sees review, and on files, which hold no audience."""
    from podcast_scraper.db.settings import corpus_served_from_rows

    if viewer.sees_review or not ids or not corpus_served_from_rows():
        return set()
    from podcast_scraper.db import graph
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.search.corpus_search import shown_insight_ids_among

    insights = {i for i in ids if i.startswith("insight:")}
    rest = ids - insights
    with read_connection(corpus_ro_engine()) as conn:
        every = graph.carried_by(conn, rest, viewer=Viewer.ADMIN)
        hidden = every - graph.carried_by(conn, every, viewer=viewer)
        hidden |= rest & graph.clusters_named_for_unseen(conn, viewer=viewer)
    if insights:
        shown = shown_insight_ids_among(root, insights, viewer=Viewer.ADMIN)
        hidden |= shown - shown_insight_ids_among(root, shown, viewer=viewer)
    return hidden


def _without(node: Any, hidden: set[str]) -> Any:
    """``node`` less every list entry whose own id field names a hidden id, and hidden ids taken
    out of every ``*_ids`` list. A copy; the stored output is shared."""
    if isinstance(node, dict):
        return {
            key: (
                [v for v in value if v not in hidden]
                if _ID_FIELD.search(key) and isinstance(value, list)
                else _without(value, hidden)
            )
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_without(item, hidden) for item in node if not _names_hidden(item, hidden)]
    return node


def _names_hidden(item: Any, hidden: set[str]) -> bool:
    """Whether the row names a hidden id: in an id field, or in an ids list of a row that carries
    a label or name, which can be that member's own (a co-appearance community is labelled and
    slugged by its anchor member's name, and counts its members; the fable advisor's review,
    2026-12-14)."""
    if not isinstance(item, dict):
        return False
    for key, value in item.items():
        if not _ID_FIELD.search(key):
            continue
        if isinstance(value, str) and value in hidden:
            return True
        if isinstance(value, list) and any(isinstance(v, str) and v in hidden for v in value):
            if any(_NAME_FIELD.search(k) for k in item):
                return True
    return False


def screened_for(root: Path, data: Any, *, viewer: Viewer) -> Any:
    """A corpus enrichment output as ``viewer`` may read it: every row naming something only a
    show in review carries is dropped. The corpus enrichers build over public shows, but moving a
    show to review does not rerun them, so until their next run the stored outputs still name its
    people and topics; this screens them at read time (database's ruling, 2026-12-12). The counts
    of a kept row still include the show's episodes until that run (RFC-138 §5)."""
    hidden = review_only_ids(root, _named_ids(data, set()), viewer=viewer)
    return _without(data, hidden) if hidden else data


def as_int(value: Any) -> int:
    """``value`` as an int; 0 when it is empty or not a number."""
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def norm_entity_id(value: Any) -> str:
    """Drop graph id prefixes (``g:`` / ``k:`` / ``kg:``) so ids compare like the client norm."""
    return _ID_PREFIX_RE.sub("", str(value or ""))


def filtered_entity_signals(root: Path, kind: str, id: str, *, viewer: Viewer) -> dict[str, Any]:
    """Corpus enrichment signals filtered to ONE person/topic (the entity-card projection).

    Every corpus-scope enricher list is pre-filtered to the rows that touch the focused entity, so a
    caller reads a few KB instead of the whole (up to ~25 MB) corpus payload. Shared by the consumer
    ``/api/app/corpus/entity-signals`` (single platform corpus) and the operator
    ``/api/corpus/entity-signals`` (``?path=``-scoped viewer) — same filter, different root.
    """
    self_id = norm_entity_id(id)
    raw = corpus_signals(root, _PERSON_ENRICHERS if kind == "person" else _TOPIC_ENRICHERS)
    out: dict[str, Any] = {}
    people = person_display(root) if kind == "person" else None

    def _hit(*ids: Any) -> bool:
        return any(norm_entity_id(i) == self_id for i in ids)

    def _filtered(enricher: str, list_key: str, keep: Any) -> None:
        env = raw.get(enricher)
        if not isinstance(env, dict):
            return
        items_any = env.get(list_key)
        if not isinstance(items_any, list):
            return
        kept = [it for it in items_any if isinstance(it, dict) and keep(it)]
        if kept:
            out[enricher] = spell_enrichment_people(enricher, {list_key: kept}, people)

    if kind == "person":
        # grounding_rate deliberately absent — see _PERSON_ENRICHERS (#1927).
        _person_rows(raw, out, id, read_hooks.served_id_map(root), people, root, viewer=viewer)
    else:
        _filtered("temporal_velocity", "topics", lambda r: _hit(r.get("topic_id")))
        _filtered(
            "topic_cooccurrence_corpus",
            "pairs",
            lambda r: _hit(r.get("topic_a_id"), r.get("topic_b_id")),
        )

    screened: dict[str, Any] = screened_for(root, out, viewer=viewer)
    # A container the screen emptied would still say the id was there; an unknown id has none
    # (Player's reviewer, 2026-12-13).
    return {k: v for k, v in screened.items() if _has_rows(v) or not _has_rows(out[k])}


def _has_rows(node: Any) -> bool:
    """Whether ``node`` holds a non-empty list anywhere."""
    if isinstance(node, list):
        return bool(node)
    if isinstance(node, dict):
        return any(_has_rows(v) for v in node.values())
    return False


def _shown_pairs(
    pairs: list[dict[str, Any]], root: Path, *, viewer: Viewer
) -> list[dict[str, Any]]:
    """The consensus pairs whose two insights the episode view shows: the enricher pairs every
    insight, and a pair carries its insights' ids and text (the operator's 2026-12-01 rule)."""
    if not pairs:
        return pairs
    from podcast_scraper.search.corpus_search import shown_insight_ids_among

    shown = shown_insight_ids_among(
        root, [p.get(k) for p in pairs for k in ("insight_a_id", "insight_b_id")], viewer=viewer
    )
    return [p for p in pairs if p.get("insight_a_id") in shown and p.get("insight_b_id") in shown]


def _person_rows(
    raw: dict[str, Any],
    out: dict[str, Any],
    person_id: str,
    id_map: dict[str, str],
    people: Any,
    root: Path,
    *,
    viewer: Viewer,
) -> None:
    """One person's co-appearance and consensus rows, every id of the person joined.

    The enrichers count raw episode ids, so a joined person's rows sit under several ids, and a
    partner with two ids would be listed twice under one spelling. The card's person matches by
    group; each row is turned so its own side carries ``person_id`` (the client orients on it) and
    the partner its canonical id. Co-appearance rows of one partner merge, their episode counts
    summed: they come from different ids, so different episodes, except where one episode lists
    the person twice (D2 item 8). A row pairing the person with themselves is dropped.
    """
    canonical = lambda i: id_map.get(norm_entity_id(i), norm_entity_id(i))  # noqa: E731
    self_group = canonical(person_id)

    def _turned(row: dict[str, Any]) -> dict[str, Any] | None:
        a, b = canonical(row.get("person_a_id")), canonical(row.get("person_b_id"))
        if a == b or self_group not in (a, b):
            return None
        new = dict(row)
        own, other = ("a", "b") if a == self_group else ("b", "a")
        new[f"person_{own}_id"] = person_id
        new[f"person_{other}_id"] = canonical(row.get(f"person_{other}_id"))
        return new

    def _rows(enricher: str, list_key: str) -> list[dict[str, Any]]:
        env = raw.get(enricher)
        items = env.get(list_key) if isinstance(env, dict) else None
        if not isinstance(items, list):
            return []
        turned = (_turned(it) for it in items if isinstance(it, dict))
        return [t for t in turned if t is not None]

    pairs: dict[str, dict[str, Any]] = {}
    for row in _rows("guest_coappearance", "pairs"):
        other = row["person_b_id"] if row["person_a_id"] == person_id else row["person_a_id"]
        if other in pairs:
            pairs[other]["episode_count"] = as_int(pairs[other].get("episode_count")) + as_int(
                row.get("episode_count")
            )
        else:
            pairs[other] = row
    if pairs:
        merged = sorted(pairs.values(), key=lambda r: -as_int(r.get("episode_count")))
        out["guest_coappearance"] = spell_enrichment_people(
            "guest_coappearance", {"pairs": merged}, people
        )
    consensus = _shown_pairs(_rows("topic_consensus", "consensus"), root, viewer=viewer)
    if consensus:
        out["topic_consensus"] = spell_enrichment_people(
            "topic_consensus", {"consensus": consensus}, people
        )


__all__ = [
    "as_int",
    "corpus_signals",
    "filtered_entity_signals",
    "norm_entity_id",
    "parse_envelope",
    "read_corpus_signals",
    "review_only_ids",
    "screened_for",
]
