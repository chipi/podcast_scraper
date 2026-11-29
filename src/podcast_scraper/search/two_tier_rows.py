"""The two-tier index built from rows (nf-w-public-search steps 2-3; the operator, 2026-11-28: the
index is built from rows only).

The walk is over the served podcast items of ``content_items``. Each item is read in one
``REPEATABLE READ`` transaction as ``pipeline_rw``: its documents
(``rows_source.item_docs_from_rows``, the same ``(doc_id, text)`` the file build makes), their
fingerprint (``_episode_fingerprint``), and, when that is not the item's ``index_fingerprints``
row for the model, its vectors through ``db.embeddings.get_or_embed`` (a text embedded before is
never embedded again) and its insights' grounding quotes. The documents are made and flushed by
the file build's own ``_episode_documents`` and ``_TierWriter``.

What differs from the file build, by database's design:

- the fingerprints are ``index_fingerprints`` rows (scope ``item``), not a sidecar file, and an
  item's row is written only after its documents are in LanceDB and its stale rows pruned;
- a re-indexed item is pruned to exactly what it emitted, in every tier it can have rows in,
  ``segment_nonen`` too. The file build's partial-artifact guard (#2158) is not applied: an item
  read in one transaction cannot be half-written, so a smaller set is the item's real set;
- an item that is no longer served, or no longer exists, loses its rows, its vectors and its
  fingerprint, whether or not it has a fingerprint (a first build that failed leaves rows with
  none); a re-indexed item loses the vectors of the objects it no longer has (a dropped chunk or
  bullet), read from the rows the index holds for it.

Storylines and news are still built from the corpus directory by the file build's own functions
(their own steps of nf-w-public-search), so this needs ``corpus_dir`` for them.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from sqlalchemy import and_, delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine

from .. import stage_hooks as _stage_hooks
from ..db.embeddings import delete_embeddings, get_or_embed
from ..db.engines import pipeline_rw_engine
from ..db.schema import content_items, index_fingerprints
from ..db.settings import (  # noqa: F401 - NoCorpusDatabase is this module's to raise
    NoCorpusDatabase,
    require_pipeline_for_index,
)
from ..language_withdrawal import EPISODE_TIERS
from ..languages import primary_language, TARGET_LANGUAGE
from .backends.lancedb_backend import LanceDBBackend
from .groupings import storyline_index_rows
from .rows_source import item_docs_from_rows, Row
from .two_tier_indexer import (
    _build_news_rows,
    _checkpoint_every,
    _embed,
    _episode_documents,
    _episode_fingerprint,
    _finalize_index_build,
    _plan_reindex_clear,
    _prune_orphaned_storylines,
    _TierWriter,
    DEFAULT_MODEL,
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_TARGET_TOKENS,
    DEFAULT_UPSERT_BATCH_SIZE,
    storyline_documents,
    TwoTierIndexStats,
)

logger = logging.getLogger(__name__)

PODCAST = "podcast_episode"
ITEM = "item"
STORYLINE = "storyline"

#: The doc types whose ``embeddings.object_id`` is the item's natural id (database's verdicts).
_ITEM_KINDS = frozenset({"summary_short", "episode_title", "episode_description"})
#: The doc types whose object is the item's GI node (``meta["source_id"]``).
_NODE_KINDS = frozenset({"insight", "quote"})
#: KG rows: one per (item, entity), ``<item>#<entity>``.
_ENTITY_KINDS = frozenset({"kg_topic", "kg_entity"})

#: The physical tiers' logical tier, the key ``_TierWriter`` records emitted ids under.
_LOGICAL_TIER = {
    "segment": "segment",
    "segment_nonen": "segment",
    "insight": "insight",
    "aux": "aux",
}

#: The columns of an index row its ``embeddings`` key is read from, by physical tier.
_KEY_COLUMNS = {
    "segment": ("id", "episode_id"),
    "segment_nonen": ("id", "episode_id"),
    "insight": ("id", "episode_id", "source_id"),
    "aux": ("id", "episode_id", "doc_type", "source_id"),
}

Embed = Callable[[List[str]], Sequence[Sequence[float]]]
Key = Tuple[str, str]


def embedding_key(doc_id: str, meta: dict, item_natural_id: str) -> Optional[Tuple[str, str]]:
    """``(kind, object_id)`` of an index row on ``embeddings``, or ``None`` for a row that is not
    embedded: a non-English transcript chunk, whose tier keeps no vector. Raises ``ValueError``
    for a doc type with no kind, rather than index a row nothing can store the vector of."""
    doc_type = meta.get("doc_type")
    if doc_type == "transcript":
        language = primary_language(meta.get("language"))
        return None if language and language != TARGET_LANGUAGE else ("transcript", doc_id)
    if doc_type in _NODE_KINDS:
        return str(doc_type), str(meta["source_id"])
    if doc_type == "summary":
        return "summary", f"{item_natural_id}#b{meta['source_id']}"
    if doc_type in _ITEM_KINDS:
        return str(doc_type), item_natural_id
    if doc_type in _ENTITY_KINDS:
        return str(doc_type), f"{item_natural_id}#{meta['source_id']}"
    raise ValueError(f"{doc_id}: doc type {doc_type!r} has no embeddings kind")


def _row_key(tier: str, row: Dict[str, Any]) -> Optional[Key]:
    """The ``embeddings`` key of an index row, by :func:`embedding_key` on what the row stores;
    ``None`` for a row with no vector (``segment_nonen``) or too little to name its object."""
    if tier == "segment_nonen":
        return None
    doc_type = {"segment": "transcript", "insight": "insight"}.get(tier) or row.get("doc_type")
    source_id = row.get("source_id")
    if doc_type not in _ITEM_KINDS and doc_type != "transcript" and source_id is None:
        return None
    try:
        return embedding_key(
            str(row["id"]),
            {"doc_type": doc_type, "source_id": source_id},
            str(row["episode_id"]),
        )
    except ValueError:
        return None


def _indexed_keys(backend: Optional[LanceDBBackend], item: str) -> Set[Key]:
    """The ``embeddings`` keys of every row the index holds for ``item``."""
    if backend is None:
        return set()
    keys: Set[Key] = set()
    for tier in EPISODE_TIERS:
        for row in backend.episode_rows(tier, item, _KEY_COLUMNS[tier]):
            key = _row_key(tier, row)
            if key is not None:
                keys.add(key)
    return keys


def _delete_vectors(conn: Connection, model_id: str, keys: Set[Key]) -> int:
    by_kind: Dict[str, Set[str]] = {}
    for kind, object_id in keys:
        by_kind.setdefault(kind, set()).add(object_id)
    return sum(
        delete_embeddings(conn, kind, ids, model_id) for kind, ids in sorted(by_kind.items())
    )


def item_vectors(
    conn: Connection, rows: List[Row], item_natural_id: str, model_id: str, embed: Embed
) -> Dict[str, List[float]]:
    """Each embedded row's vector by ``doc_id``, through ``get_or_embed`` per kind, in the
    caller's transaction. A row with no vector (:func:`embedding_key`) is left out."""
    by_kind: Dict[str, List[Tuple[str, str, str]]] = {}
    for doc_id, text, meta in rows:
        key = embedding_key(doc_id, meta, item_natural_id)
        if key is not None:
            by_kind.setdefault(key[0], []).append((doc_id, key[1], text))
    vectors: Dict[str, List[float]] = {}
    for kind, found in sorted(by_kind.items()):
        got = get_or_embed(conn, kind, model_id, [(obj, text) for _, obj, text in found], embed)
        vectors.update({doc_id: vector for (doc_id, _, _), vector in zip(found, got)})
    return vectors


def _stored_fingerprints(engine: Engine, scope: str, model_id: str) -> Dict[str, str]:
    with engine.connect() as conn:
        found = conn.execute(
            select(index_fingerprints.c.object_id, index_fingerprints.c.fingerprint).where(
                and_(index_fingerprints.c.scope == scope, index_fingerprints.c.model == model_id)
            )
        ).all()
    return {str(r[0]): str(r[1]) for r in found}


def _served_items(engine: Engine) -> List[Tuple[int, str]]:
    with engine.connect() as conn:
        found = conn.execute(
            select(content_items.c.item_id, content_items.c.natural_id)
            .where(and_(content_items.c.content_type == PODCAST, content_items.c.served > 0))
            .order_by(content_items.c.item_id)
        ).all()
    return [(int(r[0]), str(r[1])) for r in found]


def _write_fingerprints(engine: Engine, scope: str, model_id: str, fps: Dict[str, str]) -> None:
    if not fps:
        return
    stmt = insert(index_fingerprints).values(
        [
            {"scope": scope, "object_id": obj, "model": model_id, "fingerprint": fp}
            for obj, fp in sorted(fps.items())
        ]
    )
    stmt = stmt.on_conflict_do_update(
        constraint="index_fingerprints_pkey",
        set_={"fingerprint": stmt.excluded.fingerprint, "indexed_at": stmt.excluded.indexed_at},
    )
    with engine.begin() as conn:
        conn.execute(stmt)


def _forget_fingerprints(engine: Engine, scope: str, model_id: str, object_ids: Set[str]) -> None:
    if not object_ids:
        return
    with engine.begin() as conn:
        conn.execute(
            delete(index_fingerprints).where(
                and_(
                    index_fingerprints.c.scope == scope,
                    index_fingerprints.c.model == model_id,
                    index_fingerprints.c.object_id.in_(sorted(object_ids)),
                )
            )
        )


def _prune_exactly(
    writer: _TierWriter, emitted_ids: Dict[str, Dict[str, set]], item_ids: Set[str]
) -> int:
    """Delete every row of each item in ``item_ids`` that this build did not emit, in every tier
    an item's rows can be in; an item that emitted nothing in a tier loses all its rows there."""
    if not item_ids:
        return 0
    # The backend opens on a flush: a save whose items emitted nothing at all opens the index here,
    # or their old rows would stay while their new fingerprints are written.
    backend = writer.open_existing()
    if backend is None:
        return 0
    pruned = 0
    for item in sorted(item_ids):
        for tier in EPISODE_TIERS:
            keep = emitted_ids[_LOGICAL_TIER[tier]].get(item, set())
            pruned += int(backend.prune_episode_rows(tier, item, set(keep)))
    return pruned


class _Pending:
    """Items re-indexed since the last save: their fingerprints, written only once their rows are
    flushed and pruned (``save``), so a build that fails before then re-indexes them."""

    def __init__(
        self,
        engine: Engine,
        model_id: str,
        writer: _TierWriter,
        emitted_ids: Dict[str, Dict[str, set]],
    ) -> None:
        self.engine = engine
        self.model_id = model_id
        self.writer = writer
        self.emitted_ids = emitted_ids
        self.fingerprints: Dict[str, str] = {}

    def add(self, item: str, fingerprint: str) -> None:
        self.fingerprints[item] = fingerprint
        self.writer.reindexed_episode_ids.add(item)

    def save(self, *, prune: bool) -> int:
        self.writer.flush_all()
        pruned = (
            _prune_exactly(self.writer, self.emitted_ids, set(self.fingerprints)) if prune else 0
        )
        _write_fingerprints(self.engine, ITEM, self.model_id, self.fingerprints)
        self.fingerprints.clear()
        self.writer.reindexed_episode_ids.clear()
        for by_item in self.emitted_ids.values():
            by_item.clear()
        return pruned


def _withdraw(
    writer: _TierWriter, engine: Engine, model_id: str, gone: Set[str], clear_requested: bool
) -> int:
    """Every row, vector and fingerprint of each item in ``gone``. The index is opened for it
    even when nothing else changed, or the rows would outlive their fingerprint and stay
    searchable for good; and when an index is there but cannot be opened, the fingerprints stay
    too, so a later build still knows to withdraw the rows."""
    removed = 0
    if not gone:
        return 0
    backend = None if clear_requested else writer.open_existing()
    if backend is None and not clear_requested and Path(writer.lance_path).exists():
        logger.warning(
            "two-tier index (rows): %d item(s) to withdraw, but the index at %s cannot be opened",
            len(gone),
            writer.lance_path,
        )
        return 0
    if backend is not None:
        for item in sorted(gone):
            with engine.begin() as conn:
                _delete_vectors(conn, model_id, _indexed_keys(backend, item))
            for tier in EPISODE_TIERS:
                removed += int(backend.prune_episode_rows(tier, item, keep_ids=set()))
    _forget_fingerprints(engine, ITEM, model_id, gone)
    if removed:
        logger.info("two-tier index (rows): withdrew %d row(s) of %d item(s)", removed, len(gone))
    return removed


def _indexed_items(writer: _TierWriter, clear_requested: bool) -> Set[str]:
    """Every item with a row in the index, fingerprinted or not."""
    backend = None if clear_requested else writer.open_existing()
    if backend is None:
        return set()
    found: Set[str] = set()
    for tier in EPISODE_TIERS:
        found |= backend.episode_ids(tier)
    return found


def _storylines(
    corpus: Path,
    writer: _TierWriter,
    engine: Engine,
    model_id: str,
    embed: Embed,
    index_metadata: Dict[str, dict],
    fresh: bool,
) -> Tuple[int, Set[str], Dict[str, str]]:
    """Buffer the corpus's storyline rows when any changed; returns how many were buffered, every
    storyline id, and the fingerprints to write once they are flushed.

    As in the file build, the set is the unit: when every storyline's fingerprint is its
    ``index_fingerprints`` row (scope ``storyline``) and none was added or removed, nothing is
    buffered, so an unchanged corpus opens no backend and finalizes nothing; otherwise all are,
    and ``get_or_embed`` embeds only the texts it has not embedded before."""
    rows = storyline_index_rows(corpus)
    ids = {doc_id for doc_id, _t, _m in rows}
    for doc_id, _text, meta in rows:
        index_metadata[doc_id] = {k: v for k, v in meta.items() if k != "text"}
    fps = {
        doc_id: _episode_fingerprint([(doc_id, text, meta)], model_id)
        for doc_id, text, meta in rows
    }
    if not rows or (not fresh and _stored_fingerprints(engine, STORYLINE, model_id) == fps):
        return 0, ids, {}
    with engine.begin() as conn:
        got = get_or_embed(conn, STORYLINE, model_id, [(d, t) for d, t, _ in rows], embed)
    vectors = {doc_id: vector for (doc_id, _t, _m), vector in zip(rows, got)}
    writer.buffers["aux"].extend(storyline_documents(rows, lambda doc_id, _t, _m: vectors[doc_id]))
    logger.info("indexed %d storyline row(s)", len(rows))
    return len(rows), ids, fps


def _save_storyline_fingerprints(engine: Engine, model_id: str, fps: Dict[str, str]) -> None:
    if not fps:
        return
    gone = set(_stored_fingerprints(engine, STORYLINE, model_id)) - set(fps)
    _forget_fingerprints(engine, STORYLINE, model_id, gone)
    _write_fingerprints(engine, STORYLINE, model_id, fps)


def build_two_tier_index_from_rows(
    corpus_dir: str | Path,
    lance_path: str | Path,
    *,
    engine: Engine,
    model_id: str = DEFAULT_MODEL,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    embed_dim: Optional[int] = None,
    allow_download: bool = False,
    drop_existing: bool = False,
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    embed: Optional[Embed] = None,
    limit_episodes: Optional[int] = None,
    backbone_changed_relpaths: Optional[Set[str]] = None,
) -> TwoTierIndexStats:
    """Build the two-tier LanceDB index at ``lance_path`` from the served podcast items' rows
    (this module's docstring), with ``engine`` a ``pipeline_rw`` engine. ``embed`` embeds a batch
    of texts (the configured model by default). Returns the same counts as the file build.

    ``limit_episodes`` caps the walk at the first items by ``item_id``; a limited walk withdraws
    nothing, since it has not seen what is served. ``backbone_changed_relpaths`` (RFC-118) counts,
    as the file build does, a re-indexed item whose metadata path the backbone delta called
    unchanged (``backbone_disagreements``, observational)."""
    out = Path(corpus_dir)
    clear_reason, pre_existing_tiers = _plan_reindex_clear(Path(lance_path), drop_existing)
    clear_requested = bool(clear_reason)
    if clear_requested:
        logger.info("%s: MVCC-clear (no rmtree) of LanceDB index at %s", clear_reason, lance_path)

    def _embed_texts(texts: List[str]) -> List[List[float]]:
        return [_embed(t, model_id, allow_download=allow_download) for t in texts]

    embed_batch = embed or _embed_texts
    stats = TwoTierIndexStats()
    stored = _stored_fingerprints(engine, ITEM, model_id)
    # The fingerprints are rows, so they outlive the index: an index that was deleted (``index
    # --rebuild`` removes the directory) or never finished must not be read as current, or every
    # item is skipped and the build writes nothing (#1865's failure, from the other side).
    fresh = clear_requested or LanceDBBackend(str(lance_path)).read_index_meta() is None
    save_every = _checkpoint_every()
    index_metadata: Dict[str, dict] = {}
    emitted_ids: Dict[str, Dict[str, set]] = {"segment": {}, "insight": {}, "aux": {}}
    writer = _TierWriter(
        lance_path,
        embed_dim=embed_dim,
        clear_requested=clear_requested,
        batch=upsert_batch_size,
        reindexed_episode_ids=set(),
        emitted_ids=emitted_ids,
    )
    pending = _Pending(engine, model_id, writer, emitted_ids)

    served = _served_items(engine)
    walked = served if limit_episodes is None else served[: max(0, limit_episodes)]
    for item_id, natural_id in walked:
        stats.episodes += 1
        with engine.connect() as raw:
            conn = raw.execution_options(isolation_level="REPEATABLE READ")
            with conn.begin():
                rows = item_docs_from_rows(
                    conn, item_id, target_tokens=target_tokens, overlap_tokens=overlap_tokens
                )
                fingerprint = _episode_fingerprint(rows, model_id)
                if not fresh and stored.get(natural_id) == fingerprint:
                    for doc_id, _text, meta in rows:
                        index_metadata[doc_id] = {k: v for k, v in meta.items() if k != "text"}
                    stats.episodes_skipped_unchanged += 1
                    continue
                vectors = item_vectors(conn, rows, natural_id, model_id, embed_batch)
                if not clear_requested:
                    current = {
                        key
                        for doc_id, _t, meta in rows
                        if (key := embedding_key(doc_id, meta, natural_id)) is not None
                    }
                    stale = _indexed_keys(writer.open_existing(), natural_id) - current
                    stats.stale_vectors_deleted += _delete_vectors(conn, model_id, stale)
                grounding_text, grounding = _stage_hooks.insight_grounding_from_rows(conn, item_id)
        if backbone_changed_relpaths is not None:
            relpath = next((m.get("source_metadata_relative_path") for _, _, m in rows), None)
            if relpath not in backbone_changed_relpaths:
                stats.backbone_disagreements += 1
        seg_docs, ins_docs, aux_docs, linked = _episode_documents(
            rows,
            lambda doc_id, _t, _m: vectors.get(doc_id, []),
            grounding_text,
            grounding,
            index_metadata,
        )
        stats.linked += linked
        pending.add(natural_id, fingerprint)
        writer.add("segment", seg_docs)
        stats.segments += len(seg_docs)
        writer.add("insight", ins_docs)
        stats.insights += len(ins_docs)
        writer.add("aux", aux_docs)
        stats.aux += len(aux_docs)
        if len(pending.fingerprints) >= save_every:
            stats.stale_rows_pruned += pending.save(prune=not clear_requested)

    storyline_added, storyline_ids, storyline_fps = _storylines(
        out, writer, engine, model_id, embed_batch, index_metadata, fresh
    )
    stats.aux += storyline_added
    stats.stale_rows_pruned += pending.save(prune=not clear_requested)
    _save_storyline_fingerprints(engine, model_id, storyline_fps)
    stats.stale_rows_pruned += _prune_orphaned_storylines(
        writer.backend, storyline_ids, clear_requested
    )
    gone = (
        set()
        if limit_episodes is not None
        else (set(stored) | _indexed_items(writer, clear_requested)) - {n for _, n in served}
    )
    stats.stale_rows_pruned += _withdraw(writer, engine, model_id, gone, clear_requested)

    _finalize_index_build(
        writer.backend,
        lance_path,
        clear_requested=clear_requested,
        pre_existing_tiers=pre_existing_tiers,
        overwritten_tiers=writer.overwritten_tiers,
        index_metadata=index_metadata,
        model_id=model_id,
    )
    _build_news_rows(writer.backend, lance_path, out, model_id, allow_download)
    return stats


def build_index_from_corpus_rows(
    corpus_dir: str | Path, lance_path: str | Path, **kwargs: Any
) -> TwoTierIndexStats:
    """:func:`build_two_tier_index_from_rows` on this process's ``pipeline_rw`` engine: the one
    entry ``index_corpus`` and ``index-two-tier`` build through. Raises :class:`NoCorpusDatabase`
    when none is configured, rather than build an index from nothing."""
    require_pipeline_for_index()
    return build_two_tier_index_from_rows(
        corpus_dir, lance_path, engine=pipeline_rw_engine(), **kwargs
    )
