"""Shared semantic corpus search (CLI + HTTP viewer)."""

from __future__ import annotations

import collections
import logging
import re
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import (
    Any,
    Callable,
    Container,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from podcast_scraper import perf_cache, read_hooks
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search.cli_handlers import (
    _enrich_hit,
    _hit_passes_cli_filters,
    _metadata_relpath_by_scope_from_corpus,
    _parse_since,
    _quotes_for_insight,
    merged_episode_gi_paths,
    with_supporting_quotes,
)
from podcast_scraper.search.episode_gi import (
    episode_gi,
    gi_view,
    is_rows,
    rows_episode_gi,
    RowsEpisodeGi,
    shown_insight_ids,
    speaker_ids,
    topic_key,
    topic_keys,
)
from podcast_scraper.search.groupings import (
    load_theme_enrichment_map,
    STORYLINE_DOC_TYPE,
    storyline_episode_ids,
    top_storylines_by_member_count,
)
from podcast_scraper.search.hybrid_search import (
    _AUX_DOC_TYPES,
    hybrid_candidates,
    QueryEmbeddingError,
)
from podcast_scraper.search.indexer import is_source_layer_chunk
from podcast_scraper.search.protocol import SearchResult
from podcast_scraper.server.audience_filter import audience_for, AudienceFilter

logger = logging.getLogger(__name__)

#: Hits dropped since the process started, by reason: ``no_row``, ``not_served``, ``withheld``
#: (transcript hits, :func:`_hydrate_transcript_hits`) and ``in_review`` (any hit of a show in
#: review, for a viewer who does not see review).
HYDRATION_DROPS: collections.Counter[str] = collections.Counter()

_DEDUPE_KG_DOC_TYPES = frozenset({"kg_entity", "kg_topic"})
_KG_SURFACE_MAX_EPISODE_IDS = 48


def _normalize_kg_surface_text(text: str) -> str:
    """Lowercase, trim, collapse whitespace (aligns with graph Entity/Topic name dedupe idea)."""
    raw = (text or "").lower().strip()
    return re.sub(r"\s+", " ", raw)


def dedupe_kg_surface_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge duplicate ``kg_entity`` / ``kg_topic`` hits that share the same embedded surface text.

    Keeps the highest-scoring row first in list order; adds ``kg_surface_match_count`` and
    ``kg_surface_episode_ids`` when more than one episode contributed.
    """
    out: List[Dict[str, Any]] = []
    kg_winners: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        meta = row.get("metadata")
        if not isinstance(meta, dict):
            meta = {}
        dt = meta.get("doc_type")
        if dt not in _DEDUPE_KG_DOC_TYPES:
            out.append(row)
            continue
        text = str(row.get("text") or "")
        sk = f"{dt}\0{_normalize_kg_surface_text(text)}"
        if sk not in kg_winners:
            kg_winners[sk] = row
            out.append(row)
            continue
        winner = kg_winners[sk]
        wmeta = winner.get("metadata")
        if not isinstance(wmeta, dict):
            wmeta = {}
            winner["metadata"] = wmeta
        ep = meta.get("episode_id")
        new_id = ep.strip() if isinstance(ep, str) and ep.strip() else None

        collected: List[str] = []
        seen: Set[str] = set()
        raw_prev = wmeta.get("kg_surface_episode_ids")
        if isinstance(raw_prev, list):
            for x in raw_prev:
                if isinstance(x, str) and x.strip() and x.strip() not in seen:
                    seen.add(x.strip())
                    collected.append(x.strip())
        else:
            w_ep = wmeta.get("episode_id")
            if isinstance(w_ep, str) and w_ep.strip() and w_ep.strip() not in seen:
                seen.add(w_ep.strip())
                collected.append(w_ep.strip())
        if new_id and new_id not in seen:
            seen.add(new_id)
            collected.append(new_id)
        wmeta["kg_surface_episode_ids"] = collected[:_KG_SURFACE_MAX_EPISODE_IDS]
        wmeta["kg_surface_match_count"] = len(collected)
    return out


@dataclass
class CorpusSearchOutcome:
    """Result of ``run_corpus_search`` (HTTP maps this to JSON; CLI maps to exit codes)."""

    results: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    """Machine-readable: ``empty_query``, ``no_index``, ``load_failed``, ``embed_failed``."""
    detail: Optional[str] = None
    """Optional human/debug message (logged server-side; may be omitted in API)."""
    lift_stats: Optional[Dict[str, int]] = None
    """Per-response lift counters; set on success after ``top_k`` slice."""


def _attach_topic_cluster_metadata(rows: List[Dict[str, Any]], corpus_root: Path) -> None:
    """Join ``topic_clusters.json`` into ``kg_topic`` metadata (query-time join); served from rows,
    the published build's themes (:func:`_served_groupings`)."""
    m = (
        _served_groupings(corpus_root)[0]
        if _from_rows()
        else load_theme_enrichment_map(corpus_root)
    )
    if not m:
        return
    for row in rows:
        meta = row.get("metadata")
        if not isinstance(meta, dict):
            continue
        if meta.get("doc_type") != "kg_topic":
            continue
        sid = meta.get("source_id")
        if not isinstance(sid, str) or not sid.strip():
            continue
        info = m.get(sid.strip())
        if info:
            meta["topic_cluster"] = dict(info)


def _attach_storyline_metadata(
    rows: List[Dict[str, Any]], corpus_root: Path
) -> List[Dict[str, Any]]:
    """Join the theme-cluster artifact into ``storyline`` hits, and DROP hits whose cluster is gone.

    A query-time join, the sibling of :func:`_attach_topic_cluster_metadata`, and it is required
    rather than decorative for two reasons found in review:

    * **The indexed row cannot carry these fields.** The aux schema has no label/size/anchor
      columns, and the read path rebuilds hit metadata from a fixed field list
      (``hybrid_search._to_search_result``), so anything the indexer put in the row's metadata dict
      never reaches a caller. Without this join a client sees ``source_id`` only and renders the raw
      ``thc:`` slug as the title.
    * **``anchor_topic_id`` is what a storyline is OPENED by.** There is no storyline endpoint — the
      anchor topic's card IS the storyline — so a link built from the ``thc:`` id 404s. The anchor
      lives in the artifact, not the index.

    Dropping hits for clusters that no longer exist is the read-side half of orphan handling:
    ``thc:`` ids are label-derived, so a relabelled or re-anchored cluster mints a NEW id and the
    old row lingers in the index until a build prunes it. A user must never be offered a storyline
    that is gone.
    """
    if not any(
        isinstance(r.get("metadata"), dict) and r["metadata"].get("doc_type") == STORYLINE_DOC_TYPE
        for r in rows
    ):
        return rows
    # The episodes a storyline draws on, so a listening-scoped caller can decide whether it is
    # "mine". A storyline has no single episode, so this union IS its only membership.
    if _from_rows():
        _, summaries, episodes_by_cluster = _served_groupings(corpus_root)
    else:
        summaries = {
            str(s["id"]): s
            for s in top_storylines_by_member_count(corpus_root, 10_000, min_members=1)
        }
        episodes_by_cluster = storyline_episode_ids(corpus_root)
    out: List[Dict[str, Any]] = []
    for row in rows:
        meta = row.get("metadata")
        if not isinstance(meta, dict) or meta.get("doc_type") != STORYLINE_DOC_TYPE:
            out.append(row)
            continue
        sid = meta.get("source_id")
        info = summaries.get(str(sid).strip()) if isinstance(sid, str) else None
        if info is None:
            continue  # orphaned row — the cluster it names no longer exists
        meta["storyline_label"] = info["label"]
        meta["storyline_size"] = info["size"]
        meta["anchor_topic_id"] = info["anchor_topic_id"]
        meta["storyline_episode_ids"] = sorted(episodes_by_cluster.get(str(sid).strip(), ()))
        out.append(row)
    return out


def _hide_review_members(rows: List[Dict[str, Any]], *, viewer: Viewer) -> List[Dict[str, Any]]:
    """For a viewer who does not see review, a storyline hit's ``storyline_episode_ids`` without
    the episodes of a show in review, and no storyline hit whose every member is one: storylines
    are built over every audience (RFC-138), and a storyline hit has no episode of its own for the
    drops by episode to judge. Read only when a storyline names an episode."""
    if viewer.sees_review or not any(
        isinstance(m := r.get("metadata"), dict) and m.get("storyline_episode_ids") for r in rows
    ):
        return rows
    hidden = _not_public_episodes()
    out: List[Dict[str, Any]] = []
    for row in rows:
        meta = row.get("metadata")
        if isinstance(meta, dict) and (members := meta.get("storyline_episode_ids")):
            shown = [e for e in members if e not in hidden]
            if not shown:
                HYDRATION_DROPS["in_review"] += 1
                continue
            meta["storyline_episode_ids"] = shown
        out.append(row)
    return out


def _from_rows() -> bool:
    from podcast_scraper.db.settings import corpus_served_from_rows

    return corpus_served_from_rows()


#: ``(theme map by topic id, storyline summaries by id, storyline episode ids by id)``.
_Groupings = Tuple[
    Dict[str, Dict[str, str]], Dict[str, Dict[str, Any]], Dict[str, "frozenset[str]"]
]


def _served_groupings(corpus_root: Path) -> _Groupings:
    """Served from rows, what the search joins read from the themes and storylines files, from the
    published cluster build (``intents.clusters_of_kind``): no corpus file is opened. Cached on the
    catalog token, as :func:`_speaker_id_map` is; the clusters are ``groupings_served``'s cached
    read, so a cold request reads the themes once, not once for each (database's review R2.3)."""
    from podcast_scraper.search import groupings, groupings_rows, groupings_served
    from podcast_scraper.server import catalog_cache

    # Before the cache: a value built while an extension was installed is not served after.
    if not groupings.available():
        return {}, {}, {}

    def _read() -> _Groupings:
        themes, storylines = groupings_served._clusters()
        summaries = {
            c["natural_id"]: s for c in storylines if (s := groupings_rows.storyline_summary(c))
        }
        episodes = {c["natural_id"]: groupings_rows.storyline_episode_ids(c) for c in storylines}
        return groupings_rows.theme_map(themes), summaries, episodes

    found: _Groupings = perf_cache.get_or_compute(
        "search_groupings", "rows", catalog_cache.catalog_token(), _read, stale_ok=True
    )
    return found


def _chunk_rows(natural_ids: List[str]) -> List[Dict[str, Any]]:
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine

    found: List[Dict[str, Any]] = []
    with corpus_ro_engine().connect() as conn:
        for start in range(0, len(natural_ids), intents.MAX_KEYS):
            batch = natural_ids[start : start + intents.MAX_KEYS]
            found.extend(intents.chunks_by_natural_ids(conn, batch))
    return found


def _english_passages(wanted: List[Any]) -> Dict[str, str]:
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine

    found: Dict[str, str] = {}
    with corpus_ro_engine().connect() as conn:
        for start in range(0, len(wanted), intents.MAX_KEYS):
            found.update(intents.english_passages(conn, wanted[start : start + intents.MAX_KEYS]))
    return found


#: At most this many items' English bodies are kept per catalog token, the oldest dropped first.
_ENGLISH_BODIES_MAX = 256


def _english_bodies(items: List[int]) -> Dict[int, str]:
    """The items' English transcripts, kept per item until the catalog token moves (one dict per
    token in ``perf_cache``, so its ``clear`` empties it): each search with a source-layer hit read
    them again, whole (the fable advisor's review, 2026-12-14)."""
    from podcast_scraper.db import engines, intents
    from podcast_scraper.server import catalog_cache

    kept: "collections.OrderedDict[int, str]" = perf_cache.get_or_compute(
        "search_english_bodies", "items", catalog_cache.catalog_token(), collections.OrderedDict
    )
    found: Dict[int, str] = {i: kept[i] for i in items if i in kept}
    missing = [i for i in items if i not in kept]
    if missing:
        read: Dict[int, str] = {}
        with engines.corpus_ro_engine().connect() as conn:
            for start in range(0, len(missing), intents.MAX_KEYS):
                batch = missing[start : start + intents.MAX_KEYS]
                read.update(intents.english_bodies(conn, batch))
        found.update(read)
        kept.update(read)
        while len(kept) > _ENGLISH_BODIES_MAX:
            kept.popitem(last=False)
    return found


def _quote_rows(natural_ids: List[str], *, viewer: Viewer) -> List[Dict[str, Any]]:
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine

    found: List[Dict[str, Any]] = []
    with corpus_ro_engine().connect() as conn:
        for start in range(0, len(natural_ids), intents.MAX_KEYS):
            batch = natural_ids[start : start + intents.MAX_KEYS]
            found.extend(intents.quotes_by_natural_ids(conn, batch, viewer=viewer))
    return found


def _lift_rows(natural_ids: List[str], *, viewer: Viewer) -> Dict[str, Dict[str, Any]]:
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine

    found: Dict[str, Dict[str, Any]] = {}
    with corpus_ro_engine().connect() as conn:
        for start in range(0, len(natural_ids), intents.MAX_KEYS):
            batch = natural_ids[start : start + intents.MAX_KEYS]
            found.update(intents.transcript_lifts(conn, batch, viewer=viewer))
    return found


def _lift_transcript_hits(
    rows: List[Dict[str, Any]],
    visible: Optional[Container[Any]] = None,
    fetch: Optional[Callable[[List[str]], Dict[str, Dict[str, Any]]]] = None,
    *,
    viewer: Viewer,
) -> None:
    """Set ``lifted`` on the transcript hits a shown insight's quote overlaps
    (``intents.transcript_lifts``, plan row 22 search M2), in place. The hits carry no char
    offsets, so the GI-file lift never fired on /api/search; the chunk's range is matched to the
    quotes' ranges in rows instead, as the hits are hydrated from rows. A source-layer chunk is
    not lifted (RFC-124 §6.2), nor one whose insight ``visible`` (``(episode, insight)``) does
    not hold."""
    ids = [
        str(r["doc_id"])
        for r in rows
        if isinstance(r.get("metadata"), dict)
        and r["metadata"].get("doc_type") == "transcript"
        and not is_source_layer_chunk(r["metadata"])
    ]
    if not ids:
        return
    lifts = (fetch or partial(_lift_rows, viewer=viewer))(list(dict.fromkeys(ids)))
    if isinstance(visible, _VisibleInsights):
        # Judged from the lifted insights alone: building their episodes' GI cost a search one
        # GI build per lifted episode (batch 3 item 22).
        visible.answer(
            [
                (row["metadata"].get("episode_id"), lifts[str(row["doc_id"])]["insight"]["id"])
                for row in rows
                if str(row.get("doc_id")) in lifts
            ]
        )
    for row in rows:
        lifted = lifts.get(str(row.get("doc_id")))
        if lifted is None:
            continue
        episode_id = row["metadata"].get("episode_id")
        if visible is not None and (episode_id, lifted["insight"]["id"]) not in visible:
            continue
        row["lifted"] = lifted


def _canonical_rows(natural_ids: List[str], *, viewer: Viewer) -> Dict[str, Dict[str, Any]]:
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine

    with corpus_ro_engine().connect() as conn:
        return intents.canonical_of(conn, natural_ids, viewer=viewer)


def _no_canonicals(_natural_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    return {}


def _hit_insight_id(row: Dict[str, Any]) -> Optional[str]:
    meta = row.get("metadata")
    if isinstance(meta, dict) and meta.get("doc_type") == "insight":
        source_id = meta.get("source_id")
        return source_id if isinstance(source_id, str) else None
    return None


def _group_by_canonical(
    rows: List[Dict[str, Any]],
    seen: Set[str],
    fetch: Optional[Callable[[List[str]], Dict[str, Dict[str, Any]]]] = None,
    *,
    viewer: Viewer,
) -> List[Dict[str, Any]]:
    """One insight hit per canonical insight (plan row 27): the first in rank order, a later
    member of a canonical already in ``seen`` (this page's, across the calls that fill it) is
    dropped. Every insight hit's ``metadata`` and every lifted insight carry ``canonical_id``,
    ``other_episode_count`` and ``show_count`` (``intents.canonical_of``; null, 0 and 0 for a
    singleton), from one call per :data:`~podcast_scraper.db.intents.MAX_KEYS` insights."""
    lifted = [
        r["lifted"]["insight"]
        for r in rows
        if isinstance(r.get("lifted"), dict) and isinstance(r["lifted"].get("insight"), dict)
    ]
    ids = [i for i in (_hit_insight_id(r) for r in rows) if i is not None]
    ids += [str(x["id"]) for x in lifted if x.get("id") is not None]
    found = (
        (fetch or partial(_canonical_rows, viewer=viewer))(list(dict.fromkeys(ids))) if ids else {}
    )

    def fields(natural_id: Any) -> Dict[str, Any]:
        c = found.get(str(natural_id))
        if c is None:
            return {"canonical_id": None, "other_episode_count": 0, "show_count": 0}
        return {k: c[k] for k in ("canonical_id", "other_episode_count", "show_count")}

    for insight in lifted:
        insight.update(fields(insight.get("id")))
    out: List[Dict[str, Any]] = []
    for row in rows:
        natural_id = _hit_insight_id(row)
        if natural_id is not None:
            own = fields(natural_id)
            row["metadata"].update(own)
            if own["canonical_id"] is not None:
                if own["canonical_id"] in seen:
                    continue
                seen.add(own["canonical_id"])
        out.append(row)
    return out


def _hydrate_quote_hits(
    rows: List[Dict[str, Any]],
    fetch: Optional[Callable[[List[str]], List[Dict[str, Any]]]] = None,
    *,
    viewer: Viewer,
) -> List[Dict[str, Any]]:
    """Quote hits read from ``evidence`` (plan row 22, H2): the text and times of each quote
    ``quote_shown`` shows (one supporting a shown insight, on a served item); every other quote
    hit, one with no ``source_id`` included, is dropped and counted as ``quote_not_shown`` in
    :data:`HYDRATION_DROPS`. The index's payload is never served for a quote."""
    quotes = [
        r["metadata"]
        for r in rows
        if isinstance(r.get("metadata"), dict) and r["metadata"].get("doc_type") == "quote"
    ]
    if not quotes:
        return rows
    ids = [str(m["source_id"]) for m in quotes if isinstance(m.get("source_id"), str)]
    shown = {
        q["natural_id"]: q
        for q in (fetch or partial(_quote_rows, viewer=viewer))(list(dict.fromkeys(ids)))
    }
    out: List[Dict[str, Any]] = []
    dropped = 0
    for row in rows:
        meta = row.get("metadata")
        if not isinstance(meta, dict) or meta.get("doc_type") != "quote":
            out.append(row)
            continue
        quote = shown.get(str(meta.get("source_id")))
        if quote is None:
            dropped += 1
            continue
        row["text"] = quote["text"]
        for key, value in (
            ("timestamp_start_ms", quote["start_ms"]),
            ("timestamp_end_ms", quote["end_ms"]),
        ):
            if value is None:
                meta.pop(key, None)
            else:
                meta[key] = value
        out.append(row)
    if dropped:
        HYDRATION_DROPS["quote_not_shown"] += dropped
    return out


def _hydrate_transcript_hits(
    rows: List[Dict[str, Any]],
    fetch: Optional[Callable[[List[str]], List[Dict[str, Any]]]] = None,
    *,
    viewer: Viewer,
    english: Optional[Callable[[List[Any]], Dict[str, str]]] = None,
    query: Optional[str] = None,
    english_bodies: Optional[Callable[[List[int]], Dict[int, str]]] = None,
) -> List[Dict[str, Any]]:
    """Transcript hits read from the corpus rows (``search_chunks`` cut from ``segments``, r-search
    slice 3): the text, times, titles and canonical speakers (``speakers``, their natural ids, and
    ``speaker_names``, id to the name every surface shows, so a client resolves none itself).
    Rows only, no file fallback (database, 2026-11-27): a hit with no row (its body changed since
    the index cut it, or no build has written its rows yet), an item not served, a withheld one, or
    one of a show in review when the viewer does not see review (RFC-138; the index is built over
    every audience) is dropped. An untimed range has no ``timestamp_*_ms``; the index gave such a
    chunk 0.

    A hit of a translated episode's source layer (``index_layer`` ``source``: a query matched the
    text as spoken) follows the query's language (the operator, 2026-12-12: "if we search in
    Spanish, I am ok to get results in Spanish, I just don't want results in Spanish if we search
    in English"); :func:`_english_for_source_layer` has the rule and its known limit.

    The drops are counted by reason in :data:`HYDRATION_DROPS`, and a call that dropped a hit for
    want of a row logs a warning: a deploy whose ``search_chunks`` is not filled drops every
    transcript hit, and the post-deploy check reads it there."""
    ids = [
        str(r["doc_id"])
        for r in rows
        if isinstance(r.get("metadata"), dict) and r["metadata"].get("doc_type") == "transcript"
    ]
    if not ids:
        return rows
    read = fetch or _chunk_rows
    chunks = {c["natural_id"]: c for c in read(list(dict.fromkeys(ids)))}
    out: List[Dict[str, Any]] = []
    dropped: collections.Counter[str] = collections.Counter()
    for row in rows:
        meta = row.get("metadata")
        if not isinstance(meta, dict) or meta.get("doc_type") != "transcript":
            out.append(row)
            continue
        chunk = chunks.get(str(row["doc_id"]))
        if chunk is None:
            dropped["no_row"] += 1
            continue
        if not chunk["served"]:
            dropped["not_served"] += 1
            continue
        if chunk["withheld"]:
            dropped["withheld"] += 1
            continue
        if chunk["audience"] != "public" and not viewer.sees_review:
            dropped["in_review"] += 1
            continue
        row["text"] = chunk["text"]
        for key, value in (
            ("timestamp_start_ms", chunk["start_ms"]),
            ("timestamp_end_ms", chunk["end_ms"]),
        ):
            if value is None:
                meta.pop(key, None)
            else:
                meta[key] = value
        if chunk["title"]:
            meta["episode_title"] = chunk["title"]
        if chunk["source_title"]:
            meta["feed_title"] = chunk["source_title"]
        meta["speakers"] = chunk["speakers"]
        meta["speaker_names"] = chunk["speaker_names"]
        out.append(row)
    out = _english_for_source_layer(
        out, chunks, english or _english_passages, query, english_bodies or _english_bodies
    )
    HYDRATION_DROPS.update(dropped)
    if dropped["no_row"]:
        logger.warning(
            "search: %d of %d transcript hits have no search_chunks row and were dropped (%s)",
            dropped["no_row"],
            len(ids),
            dict(dropped),
        )
    return out


def _searched_in_source_language(
    source: List[Dict[str, Any]],
    chunks: Dict[str, Dict[str, Any]],
    query: str,
    english_bodies: Callable[[List[int]], Dict[int, str]],
) -> bool:
    """True when ``query`` is in a source language: a query word some source-layer hit holds as a
    whole word that the hit's item's English never does. Only items with an English render are
    evidence (with none there is nothing to compare)."""
    words = list(dict.fromkeys(re.findall(r"\w+", query.lower())))
    if not words:
        return False
    item_of = {
        str(r["doc_id"]): int(i)
        for r in source
        if (i := chunks[str(r["doc_id"])].get("item_id")) is not None
    }
    items = sorted(set(item_of.values()))
    bodies = {k: v.lower() for k, v in english_bodies(items).items()} if items else {}

    def holds(text: str, word: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None

    for r in source:
        item = item_of.get(str(r["doc_id"]))
        body = None if item is None else bodies.get(item)
        if body is None:
            continue
        text = str(r.get("text") or "").lower()
        if any(holds(text, w) and not holds(body, w) for w in words):
            return True
    return False


def _english_for_source_layer(
    rows: List[Dict[str, Any]],
    chunks: Dict[str, Dict[str, Any]],
    english: Callable[[List[Any]], Dict[str, str]],
    query: Optional[str] = None,
    english_bodies: Callable[[List[int]], Dict[int, str]] = _english_bodies,
) -> List[Dict[str, Any]]:
    """Each source-layer transcript hit in the query's language (the operator, 2026-12-12).

    The query's language is read once, from lexical evidence against each hit's item's own English
    (:func:`_searched_in_source_language`): a query word a source hit holds and its item's English
    does not makes it a search in the source language, and every source hit stays as spoken.
    Otherwise it is a search in English: each hit shows the English render at its moment
    (``intents.english_passages``) with ``language`` ``en`` and ``matched_language`` the source's,
    and a hit with no English for its moment is dropped. With no query (no language to read) a
    hit with English shows it and one without keeps its source text.

    Known limit: a word spoken in the source and rendered differently in the English (a loanword
    or name the translation spells or translates otherwise, "fútbol" against "football") makes an
    English query that uses the spoken form read as a search in the source language, and the
    source hits stay as spoken. Only a query word absent from the item's whole English counts, so
    a word both renders share never decides it."""
    from podcast_scraper.search.indexer import is_source_layer_chunk

    source = [
        r
        for r in rows
        if isinstance(r.get("metadata"), dict)
        and r["metadata"].get("doc_type") == "transcript"
        and is_source_layer_chunk(r["metadata"])
    ]
    if not source:
        return rows
    if query and _searched_in_source_language(source, chunks, query, english_bodies):
        return rows
    wanted = []
    for r in dict.fromkeys(str(r["doc_id"]) for r in source):
        c = chunks[r]
        wanted.append((r, c.get("item_id"), c.get("start_ms"), c.get("end_ms")))
    found = english(wanted)
    gone: Set[int] = set()
    for row in source:
        passage = found.get(str(row["doc_id"]))
        if passage is None:
            if query:
                gone.add(id(row))
            continue
        meta = row["metadata"]
        if meta.get("language"):
            meta["matched_language"] = meta["language"]
        meta["language"] = "en"
        row["text"] = passage
    return [r for r in rows if id(r) not in gone]


def _lift_stats_for_page(enriched: List[Dict[str, Any]]) -> Dict[str, int]:
    transcript_returned = 0
    lift_applied = 0
    for r in enriched:
        meta_r = r.get("metadata")
        if isinstance(meta_r, dict) and meta_r.get("doc_type") == "transcript":
            transcript_returned += 1
        if isinstance(r.get("lifted"), dict):
            lift_applied += 1
    return {
        "transcript_hits_returned": transcript_returned,
        "lift_applied": lift_applied,
    }


def _stamp_audience(
    rows: List[Dict[str, Any]], output_dir: Path, viewer: Viewer
) -> List[Dict[str, Any]]:
    """Each hit with an episode says its audience to an admin (RFC-138 §6.1 (b)), from the
    catalog the admin reads, served from rows or from files alike. Anyone else's hits say none."""
    if not viewer.sees_review:
        return rows
    from podcast_scraper.server import catalog_cache

    audience_of = {
        r.episode_id: r.audience
        for r in catalog_cache.cached_catalog(output_dir, viewer=viewer)
        if r.episode_id
    }
    for r in rows:
        meta = r.get("metadata")
        if isinstance(meta, dict) and (value := audience_of.get(str(meta.get("episode_id") or ""))):
            meta["audience"] = audience_for(viewer, value)
    return rows


def _enrich_lift_and_slice(
    filtered: List[SearchResult],
    output_dir: Path,
    gi_cache: Mapping[str, Any],
    rel_by_scope: Dict[str, str],
    *,
    top_k: int,
    dedupe_kg_surfaces: bool,
    visible: Optional[Container[Any]] = None,
    viewer: Viewer,
    query: Optional[str] = None,
) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    from podcast_scraper.identity.display import person_display

    people = person_display(output_dir)
    from_rows = _from_rows()
    # Served from rows the catalog fills the hit's path and titles (:func:`_fill_from_catalog`);
    # the metadata.json walk does not run.
    title_cache: Optional[Dict[str, tuple[str, str]]] = None if from_rows else {}
    docs: Dict[str, Any] = {}
    canonicals_seen: Set[str] = set()

    rows_gi = gi_cache if isinstance(gi_cache, RowsEpisodeGi) else None

    def insight_episodes(metas: Iterable[Mapping[str, Any]]) -> List[str]:
        return list(
            dict.fromkeys(
                e
                for m in metas
                if m.get("doc_type") == "insight" and isinstance(e := m.get("episode_id"), str)
            )
        )

    def finish(
        hits: List[SearchResult], quotes: bool = True, lift: bool = True
    ) -> List[Dict[str, Any]]:
        if quotes and rows_gi is not None:
            # An insight hit's supporting quotes read its episode's GI: the batch's together.
            rows_gi.prefetch(insight_episodes(h.metadata for h in hits))
        enriched = [
            _enrich_hit(
                h,
                gi_cache if quotes else {},
                metadata_relpath_by_scope=rel_by_scope,
                corpus_root=None if from_rows else output_dir,
                title_cache=title_cache,
                people=people,
                docs=docs if quotes else None,
            )
            for h in hits
        ]
        if from_rows:
            enriched = _fill_from_catalog(enriched, output_dir, viewer=viewer)
        else:
            enriched = _drop_in_review(enriched, viewer=viewer)
        # Before the lift, so a lifted hit is lifted from the text it serves.
        enriched = _hydrate_quote_hits(
            _hydrate_transcript_hits(enriched, viewer=viewer, query=query), viewer=viewer
        )
        if lift:
            _lift_transcript_hits(enriched, visible, viewer=viewer)
        # Canonical insights are rows: served from files no insight has one.
        enriched = _group_by_canonical(
            enriched, canonicals_seen, None if from_rows else _no_canonicals, viewer=viewer
        )
        if dedupe_kg_surfaces:
            enriched = dedupe_kg_surface_rows(enriched)
        _attach_topic_cluster_metadata(enriched, output_dir)
        # AFTER the topic join and BEFORE the page slice: dropping an orphaned storyline must
        # not leave a hole in the returned page.
        enriched = _hide_review_members(
            _attach_storyline_metadata(enriched, output_dir), viewer=viewer
        )
        return _stamp_audience(enriched, output_dir, viewer)

    if dedupe_kg_surfaces:
        # The surface dedupe folds every later duplicate into its winner's counts, so it needs
        # the whole candidate list. Served from rows, its insight hits' supporting quotes are
        # read for the page only: nothing before the cut reads them, and building every insight
        # hit's episode GI for them was the cost #2764 removed from judging the hits.
        whole = finish(filtered, quotes=rows_gi is None, lift=False)[:top_k]
        # The lift's visibility check builds each lifted hit's episode GI, and nothing before the
        # cut reads ``lifted``: lift the page, not the 47-67 hits behind it (#2759's review).
        _lift_transcript_hits(whole, visible, viewer=viewer)
        _group_by_canonical(
            [r for r in whole if "lifted" in r],
            set(),
            None if from_rows else _no_canonicals,
            viewer=viewer,
        )
        if rows_gi is not None:
            rows_gi.prefetch(insight_episodes(r["metadata"] for r in whole))
            for row in whole:
                meta = row["metadata"]
                if meta.get("doc_type") != "insight" or not isinstance(meta.get("source_id"), str):
                    continue
                art = episode_gi(gi_cache, meta.get("episode_id"))
                if isinstance(art, dict):
                    with_supporting_quotes(row, _quotes_for_insight(art, meta["source_id"], people))
        return whole, _lift_stats_for_page(whole)
    # Every other step works row by row and only drops rows, so enriching the candidates in rank
    # order until the page is full gives the same page as enriching all of them: episode-related
    # enriched ~2,350 hits per call to return 100 (65% of its time on the prod-sized index,
    # 2026-11-09).
    page: List[Dict[str, Any]] = []
    start, step = 0, max(top_k, 1)
    while len(page) < top_k and start < len(filtered):
        page.extend(finish(filtered[start : start + step]))
        start += step
        step *= 2
    page = page[:top_k]
    return page, _lift_stats_for_page(page)


def _query_scope(
    *,
    doc_types: Optional[Sequence[str]] = None,
    feed: Optional[str],
    since: Optional[str],
    episode_id: Optional[str],
    episode_ids: Optional[Sequence[str]],
) -> Optional[Dict[str, Any]]:
    """The scopes that go INTO the query, as LanceDB prefilters (operator 2026-10-10).

    Filtered afterwards, a scoped search ranked the whole corpus first, kept the top few hundred,
    and lost the scope's own matches on a large corpus — the Brief's search within one episode
    found nothing that way. Each prefilter here is never STRICTER than the exact check that still
    runs on the results (``_hit_passes_cli_filters``): the date is cut a day early, and the show
    match is a looser LIKE of the same substring.

    Speaker and topic name columns only some tables have, so they go in per table
    (:func:`_tier_scope`). A type filter goes in only when every requested type lives in the aux
    table, the one table with a ``doc_type`` column (a "storylines only" search otherwise ranked
    every summary and topic first and kept few storylines).
    """
    scope: Dict[str, Any] = {}
    wanted = sorted(
        {t.strip().lower() for t in doc_types or [] if isinstance(t, str) and t.strip()}
    )
    if wanted and set(wanted) <= _AUX_DOC_TYPES:
        scope["doc_type__in"] = wanted
    if episode_id:
        scope["episode_id"] = episode_id
    if episode_ids is not None:
        scope["episode_id__in"] = [e for e in episode_ids if isinstance(e, str)]
    if isinstance(feed, str) and feed.strip():
        scope["show_id__contains"] = feed.strip()
    since_dt = _parse_since(since) if isinstance(since, str) and since.strip() else None
    if since_dt is not None:
        scope["publish_date__gte"] = (since_dt - timedelta(days=1)).date().isoformat()
    return scope or None


class _InsightScope(NamedTuple):
    """One insight's scope keys, as the result filters read them from its GI file."""

    episode_id: str
    insight_id: str
    #: ``speaker_id`` of every Quote it is SUPPORTED_BY, lowercased
    #: (``_insight_passes_speaker_filter``).
    speakers: tuple[str, ...]
    #: Every ``topic:`` id it is ABOUT, and those topics' label / name / display_name (served from
    #: rows also their groups' labels), as ``topic_key``s (``_insight_passes_topic_filter``).
    topics: tuple[str, ...]
    #: Whether the episode view shows it (``insights_from_gi``'s default call):
    #: search returns only what the episode view shows.
    visible: bool = True


def _insight_scopes_from_gi(
    episode_id: str,
    artifact: Dict[str, Any],
    id_map: Optional[Dict[str, str]] = None,
    *,
    rows: bool = False,
    group_labels: Optional[Mapping[str, Sequence[str]]] = None,
) -> List[_InsightScope]:
    nodes = {n.get("id"): n for n in artifact.get("nodes") or [] if isinstance(n, dict)}
    shown = shown_insight_ids(artifact, rows)
    quotes_of: Dict[Any, List[Any]] = {}
    topics_of: Dict[Any, List[str]] = {}
    for e in artifact.get("edges") or []:
        if not isinstance(e, dict):
            continue
        frm, to = e.get("from"), e.get("to")
        if e.get("type") == "SUPPORTED_BY":
            quotes_of.setdefault(frm, []).append(to)
        elif e.get("type") == "ABOUT" and isinstance(to, str) and to.startswith("topic:"):
            topics_of.setdefault(frm, []).append(to)
    out: List[_InsightScope] = []
    for nid, node in nodes.items():
        if node.get("type") != "Insight" or not isinstance(nid, str):
            continue
        speakers: List[str] = []
        for qid in quotes_of.get(nid, []):
            q = nodes.get(qid)
            sid = ((q or {}).get("properties") or {}).get("speaker_id")
            if q and q.get("type") == "Quote" and isinstance(sid, str):
                if rows:
                    # Served from rows an insight is its first named quote's speaker's (plan row
                    # 22 H1, ``graph.first_speaker``); a raw voice's quote carries no speaker_id.
                    speakers.extend(i.lower() for i in speaker_ids(sid, id_map))
                    break
                speakers.append(sid.lower())
                canonical = (id_map or {}).get(sid)
                if canonical and canonical != sid:
                    # The group's canonical id too: a speaker scope by any of a person's ids finds
                    # the group.
                    speakers.append(canonical.lower())
        topics = topic_keys(artifact, topics_of.get(nid, []), group_labels)
        out.append(_InsightScope(episode_id, nid, tuple(speakers), tuple(topics), nid in shown))
    return out


def _speaker_id_map(output_dir: Path) -> Dict[str, str]:
    """Each joined person's written id to its canonical's, for the speaker scopes: served from rows
    the rows' joins (``kg_index.served_entity_id_map``, cached on the catalog token, one map object
    per token), else the identity hook's (``read_hooks.entity_id_map``)."""
    from podcast_scraper.db.settings import corpus_served_from_rows

    if not corpus_served_from_rows():
        return read_hooks.entity_id_map(output_dir)
    from podcast_scraper.server import catalog_cache, kg_index

    id_map: Dict[str, str] = perf_cache.get_or_compute(
        "search_speaker_id_map",
        "rows",
        catalog_cache.catalog_token(),
        lambda: kg_index.served_entity_id_map(("person",)),
        stale_ok=True,
    )
    return id_map


#: ``id(GI path map) -> (that map, its scopes)``; see :func:`_cached_insight_scopes`.
_SCOPES_BY_PATH_MAP: Dict[int, Tuple[Mapping[str, Any], List["_InsightScope"]]] = {}


def _cached_insight_scopes(output_dir: Path, *, viewer: Viewer) -> List[_InsightScope]:
    """Every insight's speaker and topic keys across the corpus, from the same GI files the result
    filters read (~1 ms per episode), built once per corpus generation.

    Memoized on the GI path map itself: :func:`cached_episode_gi_paths` hands back the same map
    object until the corpus changes, so a different map is a new generation. Keying on the corpus
    path instead would turn the caller's path into a filesystem path here (CodeQL
    py/path-injection) for no gain — the map already carries the generation.
    """
    paths = cached_episode_gi_paths(output_dir, viewer=viewer)
    hit = _SCOPES_BY_PATH_MAP.get(id(paths))
    if hit is not None and hit[0] is paths:
        return hit[1]
    id_map = _speaker_id_map(output_dir)
    from_rows = is_rows(paths)
    group_labels = getattr(paths, "topic_labels", None)
    rows: List[_InsightScope] = []
    for episode_id, value in paths.items():
        artifact = gi_view(value)
        if artifact is not None:
            rows.extend(
                _insight_scopes_from_gi(
                    episode_id, artifact, id_map, rows=from_rows, group_labels=group_labels
                )
            )
    if len(_SCOPES_BY_PATH_MAP) >= 4:  # old generations: their maps are gone from perf_cache
        _SCOPES_BY_PATH_MAP.clear()
    _SCOPES_BY_PATH_MAP[id(paths)] = (paths, rows)
    return rows


def _visible_in_episode(value: Any, rows: bool = False) -> frozenset:
    """Ids of the Insight nodes one episode's view shows (served from rows, the ``attributed``
    ones); empty when its GI cannot be read."""
    artifact = gi_view(value)
    if artifact is None:
        return frozenset()
    shown = shown_insight_ids(artifact, rows)
    return frozenset(
        n.get("id")
        for n in artifact.get("nodes") or []
        if isinstance(n, dict)
        and n.get("type") == "Insight"
        and isinstance(n.get("id"), str)
        and n.get("id") in shown
    )


class _VisibleInsights:
    """``(episode_id, insight_id)`` of every insight the episode view shows, read per episode.

    A membership test reads only that episode's GI file, once per corpus generation. A search
    asks about a few episodes, and building the set for the whole corpus first cost a cold search
    every GI file (3,153 on the 2026-11 prod copy; most of the cold digest's time). Iterating
    reads every episode, for callers that need the whole set.

    Served from rows, :meth:`answer` judges given pairs from their insights alone, so a search
    over hundreds of episodes builds none of their GI to judge its hits (batch 1, 2026-12-09).
    """

    def __init__(self, paths: Mapping[str, Any]) -> None:
        self._paths = paths
        self._rows = is_rows(paths)
        self._by_episode: Dict[str, frozenset] = {}
        self._answered: Dict[Tuple[str, str], bool] = {}

    def answer(self, pairs: Iterable[Tuple[Any, Any]]) -> None:
        """Served from rows, judge these ``(episode_id, insight_id)`` pairs in one read of their
        insights (:meth:`RowsEpisodeGi.shown_pairs`), for later membership tests; an episode
        already read keeps its own answer. Served from files it does nothing."""
        if not isinstance(self._paths, RowsEpisodeGi):
            return
        asked = [
            (e, i)
            for e, i in dict.fromkeys(pairs)
            if isinstance(e, str)
            and isinstance(i, str)
            and e not in self._by_episode
            and (e, i) not in self._answered
        ]
        if not asked:
            return
        shown = self._paths.shown_pairs([i for _e, i in asked])
        for pair in asked:
            self._answered[pair] = pair in shown

    def _episode(self, episode_id: str) -> frozenset:
        got = self._by_episode.get(episode_id)
        if got is None:
            got = _visible_in_episode(self._paths.get(episode_id), self._rows)
            self._by_episode[episode_id] = got
        return got

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 2:
            return False
        episode_id, insight_id = key
        if not isinstance(episode_id, str):
            return False
        if episode_id not in self._by_episode:
            answered = self._answered.get((episode_id, insight_id))
            if answered is not None:
                return answered
        return insight_id in self._episode(episode_id)

    def __iter__(self) -> Iterator[Tuple[str, str]]:
        for episode_id in self._paths:
            for insight_id in self._episode(episode_id):
                yield episode_id, insight_id


#: ``id(GI path map) -> (that map, its visible-insight set)``.
_VISIBLE_BY_PATH_MAP: Dict[int, Tuple[Mapping[str, Any], _VisibleInsights]] = {}


def _visible_insights(output_dir: Path, *, viewer: Viewer) -> _VisibleInsights:
    """``(episode_id, insight_id)`` of every insight the episode view shows, per corpus
    generation, read per episode as it is asked about."""
    paths = cached_episode_gi_paths(output_dir, viewer=viewer)
    hit = _VISIBLE_BY_PATH_MAP.get(id(paths))
    if hit is not None and hit[0] is paths:
        return hit[1]
    visible = _VisibleInsights(paths)
    if len(_VISIBLE_BY_PATH_MAP) >= 4:
        _VISIBLE_BY_PATH_MAP.clear()
    _VISIBLE_BY_PATH_MAP[id(paths)] = (paths, visible)
    return visible


def shown_insight_ids_among(
    output_dir: Path, insight_ids: Iterable[Any], *, viewer: Viewer
) -> Set[str]:
    """Of these insight ids, the ones the episode view shows (:func:`_visible_insights`' rule),
    for a caller that holds insight ids without their episodes (a ``topic_consensus`` pair).
    Served from rows, one read of those insights alone; building the whole visible set instead
    took 105 s cold on a full-size corpus (database, 2026-12-03)."""
    wanted = {i for i in insight_ids if isinstance(i, str)}
    if not wanted:
        return set()
    paths = cached_episode_gi_paths(output_dir, viewer=viewer)
    if isinstance(paths, RowsEpisodeGi):
        return paths.shown_among(sorted(wanted))
    return {iid for _episode, iid in _visible_insights(output_dir, viewer=viewer) if iid in wanted}


def _tier_scope(
    output_dir: Path, *, speaker: Optional[str], topic: Optional[str], viewer: Viewer
) -> Optional[Dict[str, Optional[Dict[str, Any]]]]:
    """A speaker or topic scope as per-table prefilters (``SearchQuery.tier_filters``).

    Filtered afterwards, a speaker search ranked the whole corpus, kept a few hundred rows, and
    lost that speaker's own insights whenever others outranked them. Each table gets exactly what
    the result filter (``_hit_passes_cli_filters``) would let through from it, never less — the
    exact check still runs on the results:

    * insights: the ids whose GI quotes / ABOUT topics match, resolved here from the GI files
      (served from rows, by one SQL prefilter, ``intents.insight_scope_matches``);
    * aux: a topic scope keeps ``kg_topic`` rows whose id contains it (the only aux rows a topic
      filter passes); a speaker scope leaves aux to the result filter;
    * transcript tables: a topic scope can match nothing there, so they are not read; a speaker
      scope passes them unchanged, as the result filter does.
    """
    if not speaker and not topic:
        return None
    s_key, t_key = (speaker or "").lower(), topic_key(topic or "")
    paths = cached_episode_gi_paths(output_dir, viewer=viewer)
    if isinstance(paths, RowsEpisodeGi):
        # One SQL prefilter over the rows (the shown insights, the only ones the result filter
        # keeps) instead of building every episode's GI to read its scopes.
        pairs = paths.scope_matches(
            speaker_key=s_key if speaker else None, topic_key=t_key if topic else None
        )
        episode_ids, insight_ids = {e for e, _ in pairs}, {i for _, i in pairs}
    else:
        matched = [
            r
            for r in _cached_insight_scopes(output_dir, viewer=viewer)
            if (not speaker or any(s_key in s for s in r.speakers))
            and (not topic or any(t_key in t for t in r.topics))
        ]
        episode_ids, insight_ids = {r.episode_id for r in matched}, {r.insight_id for r in matched}
    scope: Dict[str, Optional[Dict[str, Any]]] = {
        "insight": (
            {"episode_id__in": sorted(episode_ids), "source_id__in": sorted(insight_ids)}
            if episode_ids
            else None
        )
    }
    if topic and isinstance(paths, RowsEpisodeGi):
        # The index names a topic by its canonical (plan row 22, M1): the rows of every group
        # whose member's id or label matches, as the insights above are found.
        scope["aux"] = {"doc_type": "kg_topic", "source_id__in": paths.topic_canonicals(t_key)}
    elif topic:
        # A topic id is a slug: the scope's words joined by hyphens, as the result filter compares
        # them (``topic_key``).
        scope["aux"] = {"doc_type": "kg_topic", "source_id__contains": t_key.replace(" ", "-")}
    if topic:
        scope["segment"] = None
        scope["segment_nonen"] = None
    return scope


def run_corpus_search(
    output_dir: Path,
    query: str,
    *,
    doc_types: Optional[Sequence[str]] = None,
    feed: Optional[str] = None,
    since: Optional[str] = None,
    speaker: Optional[str] = None,
    topic: Optional[str] = None,
    episode_id: Optional[str] = None,
    episode_ids: Optional[Sequence[str]] = None,
    grounded_only: bool = False,
    top_k: int = 10,
    index_path: Optional[str] = None,
    embedding_model: Optional[str] = None,
    dedupe_kg_surfaces: bool = True,
    audience: AudienceFilter = "all",
    viewer: Viewer,
) -> CorpusSearchOutcome:
    """Embed ``query``, search the LanceDB index, apply metadata filters, return enriched rows.

    ``audience`` (RFC-138 §6.1) narrows an admin's search to the shows in review, as an episode
    scope that goes into the query, or to the published ones, by dropping the review shows'
    candidates; a hit with no episode (a storyline) is in neither show and kept for ``public``.
    For anyone else it changes nothing: what they search holds no review show."""
    from podcast_scraper.server import catalog_cache

    q = query.strip()
    if not q:
        return CorpusSearchOutcome(error="empty_query")
    in_review: Optional[Set[str]] = None
    if audience != "all" and viewer.sees_review:
        in_review = {
            r.episode_id
            for r in catalog_cache.cached_catalog(output_dir, viewer=viewer)
            if r.audience != "public" and r.episode_id
        }
        if audience == "review":
            episode_ids = sorted(
                in_review if episode_ids is None else in_review.intersection(episode_ids)
            )

    top_k = max(1, min(int(top_k), 100))
    types_norm: Optional[List[str]] = None
    if doc_types:
        types_norm = [x.strip().lower() for x in doc_types if isinstance(x, str) and x.strip()]
        if not types_norm:
            types_norm = None

    # ADR-099 / #995: the LanceDB two-tier index is the single search path — no FAISS
    # fallback. ``hybrid_candidates`` returns None when there is no usable index, and
    # raises ``QueryEmbeddingError`` when the index is fine but the query couldn't be
    # embedded (model missing/offline). These are distinct: re-indexing fixes the first,
    # not the second — so surface them as different error codes.
    scope = _query_scope(
        doc_types=doc_types,
        feed=feed,
        since=since,
        episode_id=episode_id,
        episode_ids=episode_ids,
    )
    tier_scope = _tier_scope(output_dir, speaker=speaker, topic=topic, viewer=viewer)

    def ranked(
        filters: Optional[Dict[str, Any]],
    ) -> Tuple[CorpusSearchOutcome, List[SearchResult]]:
        try:
            candidates = hybrid_candidates(
                output_dir,
                q,
                top_k=top_k,
                doc_types=doc_types,
                embedding_model=embedding_model,
                filters=filters,
                tier_filters=tier_scope,
            )
        except QueryEmbeddingError as exc:
            return (
                CorpusSearchOutcome(
                    error="embed_failed",
                    detail=f"query embedding failed (model missing or offline): {exc}",
                ),
                [],
            )
        if candidates is None:
            return (
                CorpusSearchOutcome(error="no_index", detail="no LanceDB index (run `cli index`)"),
                [],
            )
        if episode_ids is not None:
            wanted = {e for e in episode_ids if isinstance(e, str)}
            candidates = [c for c in candidates if c.metadata.get("episode_id") in wanted]
        if audience == "public" and in_review:
            candidates = [c for c in candidates if c.metadata.get("episode_id") not in in_review]
        outcome = _filter_and_enrich(
            candidates,
            output_dir,
            types_norm=types_norm,
            feed=feed,
            since=since,
            speaker=speaker,
            topic=topic,
            episode_id=episode_id,
            grounded_only=grounded_only,
            top_k=top_k,
            dedupe_kg_surfaces=dedupe_kg_surfaces,
            collect_cap=len(candidates),
            viewer=viewer,
            query=q,
        )
        return outcome, candidates

    outcome, candidates = ranked(scope)
    # The index holds every audience (RFC-138), so a show in review's hits take places in the
    # over-fetch window and drop after it for a viewer who does not see review; a show leading the
    # window shortened the answer below top_k, which a paged caller read as no more results
    # (Player's eighth review). Such an answer is asked once more with the index ranking only what
    # the viewer may see. Only then: the prefilter cost about 60 ms a query on the walk index
    # (725k vectors), against nothing for the unfiltered query (database, 2026-12-13).
    if outcome.error is None and not viewer.sees_review and len(outcome.results) < top_k:
        hidden = _not_public_episodes()
        if hidden and any(str(c.metadata.get("episode_id") or "") in hidden for c in candidates):
            outcome, _ = ranked({**(scope or {}), "episode_id__notin": sorted(hidden)})
    return outcome


def cached_episode_gi_paths(output_dir: Path, *, viewer: Viewer) -> Mapping[str, Any]:
    """:func:`merged_episode_gi_paths`, cached per corpus generation (``corpus_mtime``); served from
    rows, :func:`~podcast_scraper.search.episode_gi.rows_episode_gi` (each episode's GI built from
    rows, cached on the catalog token).

    Every search read these two maps by walking the WHOLE corpus (``discover_metadata_files``
    plus one JSON read per episode) -- twice per request, and most of a search's time: on prod
    2026-10-06 a search took ~4 s with them and ~0.4 s once they were cached. Worse, a directory
    walk hands the GIL back and forth on every filesystem call, so beside a CPU-bound thread (the
    cache warmer's entity-id map after a restart) each handoff waits out the switch interval:
    the same search took 186-195 s until the warmer finished, and the player post-deploy smoke
    failed on 504s. Read-only maps; callers only ``.get`` from them.
    """
    from podcast_scraper.db.settings import corpus_served_from_rows

    if corpus_served_from_rows():
        return rows_episode_gi(viewer=viewer)
    root = Path(output_dir)
    paths: Dict[str, Path] = perf_cache.get_or_compute(
        "search_episode_gi_paths",
        str(root.resolve()),
        perf_cache.corpus_mtime(root),
        lambda: merged_episode_gi_paths(output_dir),
        stale_ok=True,
    )
    return paths


def _catalog_by_item(output_dir: Path, *, viewer: Viewer) -> Dict[int, Any]:
    """The served catalog's rows by item id (``catalog_cache.cached_catalog``), cached on the
    catalog token."""
    from podcast_scraper.server import catalog_cache

    def _read() -> Dict[int, Any]:
        return {
            int(r.item_id): r
            for r in catalog_cache.cached_catalog(output_dir, viewer=viewer)
            if r.item_id
        }

    found: Dict[int, Any] = perf_cache.get_or_compute(
        "search_catalog_by_item", viewer.value, catalog_cache.catalog_token(), _read, stale_ok=True
    )
    return found


def _fill_from_catalog(
    rows: List[Dict[str, Any]], output_dir: Path, *, viewer: Viewer
) -> List[Dict[str, Any]]:
    """Served from rows, a hit's ``source_metadata_relative_path``, ``episode_title`` and
    ``feed_title`` where the hit has none: the index built from rows stores none of them. By the
    hit's episode (``intents.items_by_natural_ids``, one statement per page) to its catalog row,
    as ``rows_source`` stamps them on the file-shaped rows: no ``(untitled)`` title, no empty feed
    title. A hit with no episode (a storyline) or whose item has no catalog row gets nothing.

    The hits kept: the index is built over every audience (RFC-138), so a hit whose episode is a
    show in review is dropped here for a viewer who does not see review, whatever its doc type
    (a summary, a title, a KG topic carry the index's own text), counted as ``in_review``."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.search.rows_source import UNTITLED

    episodes = list(
        dict.fromkeys(
            str(m["episode_id"])
            for r in rows
            if isinstance(m := r.get("metadata"), dict) and m.get("episode_id")
        )
    )
    if not episodes:
        return rows
    item_of: Dict[str, int] = {}
    in_review: Set[str] = set()
    with read_connection(corpus_ro_engine()) as conn:
        for start in range(0, len(episodes), intents.MAX_KEYS):
            for item in intents.items_by_natural_ids(
                conn, episodes[start : start + intents.MAX_KEYS]
            ):
                item_of[str(item["natural_id"])] = int(item["item_id"])
                if item["audience"] != "public":
                    in_review.add(str(item["natural_id"]))
    if not viewer.sees_review and in_review:
        kept = [
            r
            for r in rows
            if not (
                isinstance(m := r.get("metadata"), dict)
                and str(m.get("episode_id") or "") in in_review
            )
        ]
        HYDRATION_DROPS["in_review"] += len(rows) - len(kept)
        rows = kept
    catalog = _catalog_by_item(output_dir, viewer=viewer)
    for r in rows:
        meta = r.get("metadata")
        if not isinstance(meta, dict):
            continue
        row = catalog.get(item_of.get(str(meta.get("episode_id") or ""), -1))
        if row is None:
            continue
        if not meta.get("source_metadata_relative_path"):
            meta["source_metadata_relative_path"] = row.metadata_relative_path
        if not meta.get("episode_title") and row.episode_title and row.episode_title != UNTITLED:
            meta["episode_title"] = row.episode_title
        if not meta.get("feed_title") and row.feed_title:
            meta["feed_title"] = row.feed_title
    return rows


def _not_public_episodes() -> frozenset[str]:
    """The natural ids of the items that are not public (a show in review's, a few), read on the
    catalog token and never stale, as :func:`catalog_cache.cached_catalog` reads its hidden set."""
    from sqlalchemy import select

    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import content_items
    from podcast_scraper.server import catalog_cache

    def _read() -> frozenset[str]:
        statement = select(content_items.c.natural_id).where(content_items.c.audience != "public")
        with read_connection(corpus_ro_engine()) as conn:
            return frozenset(str(n) for n in conn.execute(statement).scalars())

    found: frozenset[str] = perf_cache.get_or_compute(
        "search_not_public_episodes", "all", catalog_cache.catalog_token(), _read
    )
    return found


def _drop_in_review(rows: List[Dict[str, Any]], *, viewer: Viewer) -> List[Dict[str, Any]]:
    """Served from files, the hits of a show in review, whatever their type, for a viewer who does
    not see review, counted as ``in_review``: the index is built over every audience (RFC-138), and
    :func:`_fill_from_catalog`, which drops them served from rows, does not run. Before this, only
    transcript hits were dropped here (by their ``search_chunks`` row), so a review episode's title,
    description, summary and KG hits reached a listener."""
    if viewer.sees_review or not any(
        isinstance(m := r.get("metadata"), dict) and m.get("episode_id") for r in rows
    ):
        return rows
    hidden = _not_public_episodes()
    kept = [
        r
        for r in rows
        if not (
            isinstance(m := r.get("metadata"), dict) and str(m.get("episode_id") or "") in hidden
        )
    ]
    HYDRATION_DROPS["in_review"] += len(rows) - len(kept)
    return kept


def cached_metadata_relpath_by_scope(output_dir: Path) -> Dict[str, str]:
    """:func:`_metadata_relpath_by_scope_from_corpus`, cached the same way, for the same reason
    (see :func:`cached_episode_gi_paths`)."""
    root = Path(output_dir)
    relpaths: Dict[str, str] = perf_cache.get_or_compute(
        "search_metadata_relpath_by_scope",
        str(root.resolve()),
        perf_cache.corpus_mtime(root),
        lambda: _metadata_relpath_by_scope_from_corpus(output_dir),
        stale_ok=True,
    )
    return relpaths


def _filter_and_enrich(
    hits: Sequence[SearchResult],
    output_dir: Path,
    *,
    types_norm: Optional[List[str]],
    feed: Optional[str],
    since: Optional[str],
    speaker: Optional[str],
    topic: Optional[str],
    episode_id: Optional[str],
    grounded_only: bool,
    top_k: int,
    dedupe_kg_surfaces: bool,
    collect_cap: int,
    viewer: Viewer,
    query: Optional[str] = None,
) -> CorpusSearchOutcome:
    """Apply metadata filters + enrich/lift/dedupe a candidate list (backend-agnostic).

    Drives the LanceDB two-tier hybrid retrieval path (RFC-090 Phase 2 / ADR-099) — the
    single search path since FAISS was retired (#995) — producing the enriched response shape.
    """
    since_dt = _parse_since(since) if isinstance(since, str) and since.strip() else None
    gi_cache = cached_episode_gi_paths(output_dir, viewer=viewer)
    visible = _visible_insights(output_dir, viewer=viewer)
    if isinstance(gi_cache, RowsEpisodeGi):
        # Only the episodes a filter reads GI for (plan row 38): an insight's under a speaker or
        # topic filter, a quote's under a speaker filter. The page's supporting quotes build their
        # own (:func:`_enrich_lift_and_slice`); a KG hit never reads it; a transcript hit only when
        # it lifts, and the lift judges its insights alone.
        reads_gi = {"insight", "quote"} if speaker else {"insight"} if topic else set()
        candidates = (
            h.metadata.get("episode_id") for h in hits if h.metadata.get("doc_type") in reads_gi
        )
        filtered_by = list(dict.fromkeys(e for e in candidates if isinstance(e, str)))
        if filtered_by:
            gi_cache.prefetch(filtered_by)
        if isinstance(visible, _VisibleInsights):
            # Every hit is judged; built per episode, judging the insight hits built the GI of
            # every episode behind one (343 for one related query, past the api's 5 s statement
            # timeout on prod, batch 1 2026-12-09). Their insights alone answer it.
            visible.answer(
                (h.metadata.get("episode_id"), h.metadata.get("source_id"))
                for h in hits
                if h.metadata.get("doc_type") == "insight"
            )
    rel_by_scope = {} if _from_rows() else cached_metadata_relpath_by_scope(output_dir)
    id_map = _speaker_id_map(output_dir)
    filtered: List[SearchResult] = []
    for h in hits:
        dt = h.metadata.get("doc_type")
        if (
            dt == "insight"
            and (h.metadata.get("episode_id"), h.metadata.get("source_id")) not in visible
        ):
            # The episode view hides it, so search does too (D2 item 7, operator 2026-10-31).
            continue
        if types_norm and len(types_norm) > 1:
            if dt not in types_norm:
                continue
        elif types_norm and len(types_norm) == 1:
            if dt != types_norm[0]:
                continue

        if _hit_passes_cli_filters(
            h,
            feed_substr=feed,
            since_dt=since_dt,
            speaker_substr=speaker,
            topic_substr=topic,
            episode_id=episode_id,
            grounded_only=grounded_only,
            gi_by_episode=gi_cache,
            id_map=id_map,
        ):
            filtered.append(h)
        if len(filtered) >= collect_cap:
            break

    enriched, lift_stats = _enrich_lift_and_slice(
        filtered,
        output_dir,
        gi_cache,
        rel_by_scope,
        top_k=top_k,
        dedupe_kg_surfaces=dedupe_kg_surfaces,
        visible=visible,
        viewer=viewer,
        query=query,
    )
    return CorpusSearchOutcome(results=enriched, lift_stats=lift_stats)
