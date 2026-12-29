"""The two-tier index built from rows (nf-w-public-search steps 2-3; the operator, 2026-11-28: the
index is built from rows only).

The walk is over the served podcast items of ``content_items``. Each item is read in one
``REPEATABLE READ`` transaction as ``pipeline_rw``: its documents
(``rows_source.item_docs_from_rows``, the same ``(doc_id, text)`` the file build makes), their
fingerprint (``_episode_fingerprint``), and, when that is not the item's ``index_fingerprints``
row for the model, its stored vectors (``db.embeddings.lookup_vectors``: a text embedded before is
never embedded again) and its insights' grounding quotes. The transaction is closed before the
model embeds the missing texts, which are then written in a short transaction of their own
(database's review R14, 2026-12-03: no model compute while a transaction is open). The documents
are made and flushed by the file build's own ``_episode_documents`` and ``_TierWriter``.

What differs from the file build, by database's design:

- the fingerprints are ``index_fingerprints`` rows (scope ``item``), not a sidecar file, and an
  item's row is written only after its documents are in LanceDB and its stale rows pruned;
- a re-indexed item is pruned to exactly what it emitted, in every tier it can have rows in,
  ``segment_nonen`` too. The file build's partial-artifact guard (#2158) is not applied: an item
  read in one transaction cannot be half-written, so a smaller set is the item's real set;
- an item that is no longer served, or no longer exists, loses its rows and its fingerprint,
  whether or not it has a fingerprint (a first build that failed leaves rows with none);
- a stored fingerprint is trusted only while the index still has the item's rows in every tier
  its documents go to, so a tier that lost them is written again;
- a full walk ends with a sweep of ``embeddings``: every vector of this build's kinds and model
  that no served item or storyline has any more goes (a dropped chunk or bullet, a withdrawn
  item), whatever the index held, so a deleted or cleared index leaves none behind.

News is built from the rows too, through the file build's own row builders
(``news_index.news_index_rows_from_rows``), and so are the storylines: the published cluster
build's (``groupings_rows.storyline_index_rows``), not ``enrichments/topic_theme_clusters.json``.
So ``corpus_dir`` need not exist.
"""

from __future__ import annotations

import collections
import hashlib
import logging
import resource
import uuid
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    cast,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
)

from sqlalchemy import and_, delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection, Engine

from .. import stage_hooks as _stage_hooks
from ..db import leases
from ..db.embeddings import delete_embeddings, Lookup, lookup_vectors
from ..db.engines import pipeline_rw_engine
from ..db.graph import _served
from ..db.schema import content_items, embeddings, index_fingerprints, insights, sources
from ..db.search_chunks_writer import replace_item_chunks
from ..db.settings import (  # noqa: F401 - NoCorpusDatabase is this module's to raise
    NoCorpusDatabase,
    require_pipeline_for_index,
)
from ..db.viewer import Viewer
from ..language_withdrawal import EPISODE_TIERS
from ..languages import primary_language, TARGET_LANGUAGE
from ..providers.ml import embedding_loader
from .backends.lancedb_backend import LanceDBBackend
from .groupings_rows import storyline_index_rows
from .interest_index import build_interest_index, store_interest_index
from .rows_source import item_chunk_rows, item_docs_from_rows, Row

# News's index part (news_index.index_news_items) calls the news build through this module.
from .two_tier_indexer import _build_news_rows  # noqa: F401
from .two_tier_indexer import (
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
    IndexMetadataSink,
    storyline_documents,
    TwoTierIndexStats,
)

logger = logging.getLogger(__name__)

PODCAST = "podcast_episode"
ITEM = "item"
STORYLINE = "storyline"
NEWS = "news"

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

#: Every ``embeddings`` kind this build writes (``embedding_key``, the storylines and the news
#: rows): the kinds its sweep owns. Another writer's kinds are never swept.
BUILD_KINDS = frozenset(
    {"transcript", "summary", STORYLINE, NEWS, "written", "written_topic"}
    | _NODE_KINDS
    | _ITEM_KINDS
    | _ENTITY_KINDS
)

Embed = Callable[[List[str]], Sequence[Sequence[float]]]
Key = Tuple[str, str]


class LiveSet(Protocol):
    """What the sweep's live set is asked: :class:`LiveKeys`, or any set of keys."""

    def add(self, key: Key, /) -> None:
        """Hold one key."""

    def update(self, keys: Iterable[Key], /) -> None:
        """Hold every key of ``keys``."""

    def __contains__(self, key: object, /) -> bool: ...

    def __len__(self) -> int: ...


class LiveKeys:
    """A full build's live vector keys, for the sweep (:func:`_sweep_vectors`), as 8-byte
    digests. They are held from the walk's start to the sweep, through the build's memory peak
    (batch 5, the index memory probe); a set of ``(kind, object_id)`` tuples held 84 bytes a key
    for 12-character ids (tracemalloc, 150,000 keys), more for longer ones. Two keys sharing a
    digest (about 1 in 2**64 a pair) make the sweep keep a dead vector; it never deletes a live
    one."""

    def __init__(self) -> None:
        self._pending = array("q")
        self._settled: Any = None

    @staticmethod
    def _digest(key: Key) -> int:
        kind, object_id = key
        raw = f"{len(kind)}:{kind}{object_id}".encode("utf-8", "surrogatepass")
        return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little", signed=True)

    def add(self, key: Key) -> None:
        """Hold one key."""
        self._pending.append(self._digest(key))

    def update(self, keys: Iterable[Key]) -> None:
        """Hold every key of ``keys``."""
        append, digest = self._pending.append, self._digest
        for key in keys:
            append(digest(key))

    def _settle(self) -> Any:
        """The digests sorted and distinct, as one int64 array (numpy sorts in place of a
        Python int per key)."""
        import numpy as np

        if self._settled is None or self._pending:
            pending = np.frombuffer(self._pending, dtype=np.int64) if self._pending else None
            parts = [p for p in (self._settled, pending) if p is not None]
            self._settled = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
            self._pending = array("q")
        return self._settled

    def __contains__(self, key: object) -> bool:
        import numpy as np

        try:
            kind, object_id = cast(Sequence[object], key)
        except (TypeError, ValueError):
            return False
        if not (isinstance(kind, str) and isinstance(object_id, str)):
            return False
        settled = self._settle()
        digest = np.int64(self._digest((kind, object_id)))
        at = int(np.searchsorted(settled, digest))
        return at < len(settled) and settled[at] == digest

    def __len__(self) -> int:
        return int(len(self._settle()))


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
        if str(meta.get("matched_field") or "").endswith("_original"):
            # A translated episode's source title or description, beside its English (#2776).
            return str(doc_type), f"{item_natural_id}#original"
        return str(doc_type), item_natural_id
    if doc_type in _ENTITY_KINDS:
        return str(doc_type), f"{item_natural_id}#{meta['source_id']}"
    raise ValueError(f"{doc_id}: doc type {doc_type!r} has no embeddings kind")


def index_spec_of(content_type: str) -> Any:
    """The registered type's ``IndexSpec`` (#2835), which the podcast walk builds by."""
    from podcast_scraper.content_types import content_type as registered

    spec = registered(content_type).index_spec
    if spec is None:
        raise RuntimeError(f"content type {content_type!r} declares no index_spec")
    return spec


def rows_by_spec(rows: List[Row], spec: Any) -> List[Row]:
    """The item's index rows its type's ``IndexSpec`` keeps: its KG rows whatever it says
    (ADR-185, the interest index reads them); with ``searchable``, its hits too, and its
    transcript chunks only when ``transcript`` is a declared kind."""
    from podcast_scraper.content_types import TRANSCRIPT

    def kept(meta: Dict[str, Any]) -> bool:
        doc_type = meta.get("doc_type")
        if doc_type in _ENTITY_KINDS:
            return True
        if not spec.searchable:
            return False
        return doc_type != "transcript" or TRANSCRIPT in spec.document_kinds

    return [row for row in rows if kept(row[2])]


def logical_tier(doc_type: Any) -> str:
    """The logical tier a document type's rows are in: ``segment`` (``segment_nonen`` too),
    ``insight`` or ``aux``."""
    return {"transcript": "segment", "insight": "insight"}.get(str(doc_type), "aux")


def _delete_vectors(conn: Connection, model_id: str, keys: Set[Key]) -> int:
    by_kind: Dict[str, Set[str]] = {}
    for kind, object_id in keys:
        by_kind.setdefault(kind, set()).add(object_id)
    return sum(
        delete_embeddings(conn, kind, ids, model_id) for kind, ids in sorted(by_kind.items())
    )


def _build_started(engine: Engine) -> Any:
    with engine.connect() as conn:
        return conn.execute(select(func.now())).scalar_one()


def _sweep_vectors(engine: Engine, model_id: str, live: LiveSet, started: Any) -> int:
    """Delete every vector of this build's kinds and model that no served item or storyline has
    any more, and that was stored before the build started.

    The live set is every key the full walk made, skipped items included, and every news row's
    (the sweep runs after the news build), so what goes does not
    depend on what the index held: a deleted or cleared index (``index-two-tier`` always clears)
    loses nothing it needed and keeps nothing it does not. A vector written since ``started`` is
    kept: another writer may have stored it for an item this walk has not seen.

    The one narrow loss: an item that becomes served after ``_served_items`` is read, with vectors
    stored before ``started``, loses them here; the next build embeds them again."""
    dead: Set[Key] = set()
    with engine.connect() as conn:
        found = conn.execution_options(stream_results=True, yield_per=10000).execute(
            select(embeddings.c.kind, embeddings.c.object_id).where(
                and_(
                    embeddings.c.model == model_id,
                    embeddings.c.kind.in_(sorted(BUILD_KINDS)),
                    embeddings.c.created_at < started,
                )
            )
        )
        for kind, object_id in found:
            if (kind, object_id) not in live:
                dead.add((str(kind), str(object_id)))
    if not dead:
        return 0
    with engine.begin() as conn:
        removed = _delete_vectors(conn, model_id, dead)
    logger.info("two-tier index (rows): deleted %d vector(s) nothing indexes any more", removed)
    return removed


def _items_by_tier(writer: _TierWriter, clear_requested: bool) -> Dict[str, Set[str]]:
    """Every item with a row in the index, by logical tier, fingerprinted or not."""
    found: Dict[str, Set[str]] = {"segment": set(), "insight": set(), "aux": set()}
    backend = None if clear_requested else writer.open_existing()
    if backend is None:
        return found
    for tier in EPISODE_TIERS:
        found[_LOGICAL_TIER[tier]] |= backend.episode_ids(tier)
    return found


def _rows_present(rows: List[Row], item: str, present: Dict[str, Set[str]]) -> bool:
    """Whether the index has rows of ``item`` in every tier its documents go to: a stored
    fingerprint is trusted only then, so a tier that lost the item's rows is written again."""
    return all(item in present[logical_tier(meta.get("doc_type"))] for _d, _t, meta in rows)


ItemLookup = List[Tuple[List[str], Lookup]]


def item_lookups(
    conn: Connection, rows: List[Row], item_natural_id: str, model_id: str
) -> ItemLookup:
    """Each kind's stored vectors for the item's embedded rows, read in the caller's transaction,
    with the ``doc_id`` of each pair. A row with no vector (:func:`embedding_key`) is left out."""
    by_kind: Dict[str, List[Tuple[str, str, str]]] = {}
    for doc_id, text, meta in rows:
        key = embedding_key(doc_id, meta, item_natural_id)
        if key is not None:
            by_kind.setdefault(key[0], []).append((doc_id, key[1], text))
    return [
        (
            [doc_id for doc_id, _, _ in found],
            lookup_vectors(conn, kind, model_id, [(obj, text) for _, obj, text in found]),
        )
        for kind, found in sorted(by_kind.items())
    ]


def item_vectors(engine: Engine, lookups: ItemLookup, embed: Embed) -> Dict[str, List[float]]:
    """Each embedded row's vector by ``doc_id``: the missing texts are embedded with no
    transaction open, then written in one short transaction (none when every text was stored)."""
    made = [lookup.embed(embed) for _, lookup in lookups]
    vectors: Dict[str, List[float]] = {}
    if any(made):
        with engine.begin() as conn:
            got = [lookup.store(conn, m) for (_, lookup), m in zip(lookups, made)]
    else:
        got = [[v for v in lookup.found if v is not None] for _, lookup in lookups]
    for (doc_ids, _), vectors_of_kind in zip(lookups, got):
        vectors.update(zip(doc_ids, vectors_of_kind))
    return vectors


def _stored_fingerprints(engine: Engine, scope: str, model_id: str) -> Dict[str, str]:
    with engine.connect() as conn:
        found = conn.execute(
            select(index_fingerprints.c.object_id, index_fingerprints.c.fingerprint).where(
                and_(index_fingerprints.c.scope == scope, index_fingerprints.c.model == model_id)
            )
        ).all()
    return {str(r[0]): str(r[1]) for r in found}


def _served_items(
    engine: Engine, *, viewer: Viewer, content_type: str = PODCAST
) -> List[Tuple[int, str, str]]:
    """``(item_id, natural_id, source natural id)`` of every served item of ``content_type``, by
    item id."""
    with engine.connect() as conn:
        found = conn.execute(
            select(content_items.c.item_id, content_items.c.natural_id, sources.c.natural_id)
            .join(sources, sources.c.source_id == content_items.c.source_id)
            .where(
                and_(content_items.c.content_type == content_type, _served(content_items, viewer))
            )
            .order_by(content_items.c.item_id)
        ).all()
    return [(int(r[0]), str(r[1]), str(r[2])) for r in found]


def _chunk_leases(engine: Engine, natural_id: str, source: str) -> Tuple[str, int]:
    """Take what a chunk write takes (``db.search_chunks_writer``): ``corpus`` shared and the
    item's source exclusive, so a sync replacing its transcript (which clears its chunks) cannot
    interleave with the write. Returns the holder and how many leases it holds, or ``("", 0)``
    when another job holds a conflicting lease."""
    holder = f"index:{uuid.uuid4().hex[:12]}:{natural_id}"
    try:
        held = leases.acquire(
            engine,
            [
                leases.LeaseRequest(leases.CORPUS, leases.SHARED),
                leases.LeaseRequest(leases.source_resource(source), leases.EXCLUSIVE),
            ],
            holder,
        )
    except leases.LeaseRefused:
        return "", 0
    return holder, held


def _write_chunks(conn: Connection, item_id: int, rows: List[Row], holder: str, held: int) -> str:
    """The item's ``search_chunks`` from its documents' chunks (plan row 22, H1), in the item's
    transaction under the leases ``holder`` took; returns the outcome: ``written``,
    ``unchanged``, ``lease_refused`` (no leases: the next build writes them) or ``refused`` (a
    chunked body the stored segments cannot cut)."""
    if not holder:
        return "lease_refused"
    leases.heartbeat(conn, holder, held)
    try:
        chunks = item_chunk_rows(conn, item_id, rows)
    except ValueError:
        chunks = None
    if chunks is None:
        return "refused"
    return "written" if replace_item_chunks(conn, item_id, chunks) else "unchanged"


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


def forget_item_fingerprints(engine: Engine, item_natural_ids: Set[str], *, model_id: str) -> int:
    """Rung 3 for a payload the fingerprint does not hash (``grounding_confidence``, 0095): delete
    the named items' ``index_fingerprints`` rows for ``model_id``, so the next incremental build
    re-indexes exactly those items from their rows, with no new embedding. Raises ``ValueError``
    and deletes nothing when a name is no item. Returns the rows deleted."""
    names = set(item_natural_ids)
    with engine.begin() as conn:
        known = set(
            conn.execute(
                select(content_items.c.natural_id).where(content_items.c.natural_id.in_(names))
            ).scalars()
        )
        unknown = sorted(names - known)
        if unknown:
            raise ValueError(f"not an item: {', '.join(unknown)}")
        return conn.execute(
            delete(index_fingerprints).where(
                and_(
                    index_fingerprints.c.scope == ITEM,
                    index_fingerprints.c.model == model_id,
                    index_fingerprints.c.object_id.in_(sorted(names)),
                )
            )
        ).rowcount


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
    # One delete per tier, not per item and tier: each delete costs native memory (538 of them
    # for 179 changed items on ing39, about 2 MiB each on aux; batch 5 row 48).
    pruned = 0
    for tier in EPISODE_TIERS:
        emitted = emitted_ids[_LOGICAL_TIER[tier]]
        keep = {item: set(emitted.get(item, set())) for item in sorted(item_ids)}
        pruned += int(backend.prune_items_rows(tier, keep))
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
    """Every row and fingerprint of each item in ``gone`` (its vectors are not live, so the sweep
    takes them). The index is opened for it even when nothing else changed, or the rows would
    outlive their fingerprint and stay searchable for good; and when an index is there but cannot
    be opened, the fingerprints stay too, so a later build still knows to withdraw the rows."""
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
        for tier in EPISODE_TIERS:
            removed += int(backend.prune_items_rows(tier, {item: set() for item in sorted(gone)}))
    _forget_fingerprints(engine, ITEM, model_id, gone)
    if removed:
        logger.info("two-tier index (rows): withdrew %d row(s) of %d item(s)", removed, len(gone))
    return removed


def _storylines(
    writer: _TierWriter,
    engine: Engine,
    model_id: str,
    embed: Embed,
    index_metadata: IndexMetadataSink,
    fresh: bool,
) -> Tuple[int, Set[str], Dict[str, str]]:
    """Buffer the published cluster build's storyline rows when any changed; returns how many were
    buffered, every storyline id, and the fingerprints to write once they are flushed.

    As in the file build, the set is the unit: when every storyline's fingerprint is its
    ``index_fingerprints`` row (scope ``storyline``) and none was added or removed, nothing is
    buffered, so an unchanged corpus opens no backend and finalizes nothing; otherwise all are,
    and only the texts not embedded before are embedded, with no transaction open."""
    with engine.connect() as conn:
        rows = storyline_index_rows(conn)
    ids = {doc_id for doc_id, _t, _m in rows}
    for doc_id, _text, meta in rows:
        index_metadata[doc_id] = {k: v for k, v in meta.items() if k != "text"}
    fps = {
        doc_id: _episode_fingerprint([(doc_id, text, meta)], model_id)
        for doc_id, text, meta in rows
    }
    if not rows or (not fresh and _stored_fingerprints(engine, STORYLINE, model_id) == fps):
        return 0, ids, {}
    with engine.connect() as conn:
        found = lookup_vectors(conn, STORYLINE, model_id, [(d, t) for d, t, _ in rows])
    vectors = item_vectors(engine, [([d for d, _t, _m in rows], found)], embed)
    writer.buffers["aux"].extend(storyline_documents(rows, lambda doc_id, _t, _m: vectors[doc_id]))
    logger.info("indexed %d storyline row(s)", len(rows))
    return len(rows), ids, fps


def _save_storyline_fingerprints(engine: Engine, model_id: str, fps: Dict[str, str]) -> None:
    if not fps:
        return
    gone = set(_stored_fingerprints(engine, STORYLINE, model_id)) - set(fps)
    _forget_fingerprints(engine, STORYLINE, model_id, gone)
    _write_fingerprints(engine, STORYLINE, model_id, fps)


class MissingInsightRowsHook(NoCorpusDatabase):
    """The corpus has GI rows and no loaded stage adds their index rows: a build would write an
    index with no insights or quotes. A misconfiguration, like a missing ``pipeline_rw`` URL, so
    it fails rather than skips (database, 2026-11-29)."""


def missing_insight_rows_hook(conn: Connection) -> Optional[str]:
    """Why the documents made from rows would leave out the corpus's insights and quotes: it has
    GI rows and no loaded stage provides ``index_rows_from_rows``; ``None`` when they would not.
    The build and the 0055 seed both refuse on it."""
    if _stage_hooks.provides_index_rows_from_rows():
        return None
    if conn.execute(select(insights.c.insight_id).limit(1)).first() is None:
        return None
    return (
        "the corpus has GI rows, and no installed extension provides the "
        "index_rows_from_rows stage hook: the documents would hold no insights or quotes "
        "(install the extension that owns GI, so its entry point registers the hook)"
    )


def _require_insight_rows_hook(engine: Engine) -> None:
    with engine.connect() as conn:
        why = missing_insight_rows_hook(conn)
    if why is not None:
        raise MissingInsightRowsHook(why)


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
    """Build the two-tier LanceDB index at ``lance_path`` from the served items' rows (this
    module's docstring), with ``engine`` a ``pipeline_rw`` engine. ``embed`` embeds a batch
    of texts (the configured model by default). Returns the same counts as the file build.

    The build asks the registry (#2835): each type in ``content_types.indexed_types()`` runs its
    ``IndexSpec.part`` on one :class:`IndexRun`, in registry order, so podcast's walk comes first
    and opens the index the later parts write beside. A full build then sweeps every vector of
    this build's kinds that no part kept live.

    ``limit_episodes`` caps the walk at the first items by ``item_id``; a limited walk withdraws
    nothing, since it has not seen what is served. ``backbone_changed_relpaths`` (RFC-118) counts,
    as the file build does, a re-indexed item whose metadata path the backbone delta called
    unchanged (``backbone_disagreements``, observational). Nothing is read from ``corpus_dir``;
    the entry points still pass it."""
    from podcast_scraper.content_types import indexed_types

    run = IndexRun(
        corpus_dir=corpus_dir,
        lance_path=lance_path,
        engine=engine,
        model_id=model_id,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
        embed_dim=embed_dim,
        allow_download=allow_download,
        drop_existing=drop_existing,
        upsert_batch_size=upsert_batch_size,
        embed=embed,
        limit_episodes=limit_episodes,
        backbone_changed_relpaths=backbone_changed_relpaths,
    )
    for ctype in indexed_types():
        run.content_type = ctype.name
        assert ctype.index_spec is not None and ctype.index_spec.part is not None
        ctype.index_spec.part(run)
    if run.live is not None:
        run.stats.stale_vectors_deleted += _sweep_vectors(engine, model_id, run.live, run.started)
    return run.stats


@dataclass
class IndexRun:
    """One rows index build, as each type's ``IndexSpec.part`` sees it: the build's settings,
    the type being indexed (``content_type``), and what the parts share. ``backend`` is the
    index a timed walk opened (``None`` before one has); ``live`` is a full build's set of
    vector keys still current, which every part adds its own to (``None``: a limited walk,
    which sweeps nothing); ``started`` is when the build began, for the sweep."""

    corpus_dir: str | Path
    lance_path: str | Path
    engine: Engine
    model_id: str
    target_tokens: int
    overlap_tokens: int
    embed_dim: Optional[int]
    allow_download: bool
    drop_existing: bool
    upsert_batch_size: int
    embed: Optional[Embed]
    limit_episodes: Optional[int]
    backbone_changed_relpaths: Optional[Set[str]]
    content_type: str = ""
    stats: TwoTierIndexStats = field(default_factory=TwoTierIndexStats)
    backend: Any = None
    live: Optional[LiveSet] = None
    started: Any = None


def index_podcast_items(run: IndexRun) -> None:
    """Podcast's part: the walk of its served items into the segment, insight and aux tiers,
    then the storylines, the withdrawal and the finalize. The walk runs in its own frame, so what
    it held (every document's metadata, about 550 MiB on rhx's 793,033 rows) is released before
    the next part (measured 2026-12-24).

    It is podcast's alone, and runs once a build. Those tiers have no content-type column, so
    another type's rows there would be served as podcast hits, and the walk withdraws every
    indexed item it did not walk: a second walk would withdraw the first's items. Another type
    writes tables of its own, as news does."""
    if run.backend is not None or run.started is not None:
        raise RuntimeError(
            f"content type {run.content_type!r}: the podcast walk already ran in this build"
        )
    stats, backend, live, started = _build_podcast_rows(
        run.corpus_dir,
        run.lance_path,
        engine=run.engine,
        model_id=run.model_id,
        target_tokens=run.target_tokens,
        overlap_tokens=run.overlap_tokens,
        embed_dim=run.embed_dim,
        allow_download=run.allow_download,
        drop_existing=run.drop_existing,
        upsert_batch_size=run.upsert_batch_size,
        embed=run.embed,
        limit_episodes=run.limit_episodes,
        backbone_changed_relpaths=run.backbone_changed_relpaths,
        content_type=run.content_type,
    )
    run.stats = stats
    run.backend = backend
    run.live = live
    run.started = started


def _build_podcast_rows(
    corpus_dir: str | Path,
    lance_path: str | Path,
    *,
    engine: Engine,
    model_id: str,
    target_tokens: int,
    overlap_tokens: int,
    embed_dim: Optional[int],
    allow_download: bool,
    drop_existing: bool,
    upsert_batch_size: int,
    embed: Optional[Embed],
    limit_episodes: Optional[int],
    backbone_changed_relpaths: Optional[Set[str]],
    content_type: str = PODCAST,
) -> Tuple[TwoTierIndexStats, Any, Optional[LiveSet], Any]:
    """:func:`build_two_tier_index_from_rows` up to its news build: the walk, the finalize, and a
    full walk's interest index and host facts. Returns the counts, the backend it opened, a full
    walk's live keys (``None`` for a limited walk, which sweeps nothing) and the build's start."""
    _require_insight_rows_hook(engine)
    clear_reason, pre_existing_tiers = _plan_reindex_clear(Path(lance_path), drop_existing)
    clear_requested = bool(clear_reason)
    if clear_requested:
        logger.info("%s: MVCC-clear (no rmtree) of LanceDB index at %s", clear_reason, lance_path)

    def _embed_texts(texts: List[str]) -> List[List[float]]:
        return [_embed(t, model_id, allow_download=allow_download) for t in texts]

    embed_batch = embed or _embed_texts
    stats = TwoTierIndexStats()
    started = _build_started(engine)
    stored = _stored_fingerprints(engine, ITEM, model_id)
    # The fingerprints are rows, so they outlive the index: an index that was deleted (``index
    # --rebuild`` removes the directory) or never finished must not be read as current, or every
    # item is skipped and the build writes nothing (#1865's failure, from the other side).
    fresh = clear_requested or LanceDBBackend(str(lance_path)).read_index_meta() is None
    save_every = _checkpoint_every()
    index_metadata = IndexMetadataSink(Path(lance_path).parent / "metadata.json")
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
    # One scan of the index, before anything is written: what the skip trusts, and what the
    # withdrawal looks for (the walk adds rows only for served items).
    present = _items_by_tier(writer, clear_requested)
    live = LiveKeys()

    # The index is audience-blind; hydration applies the visibility rule (RFC-138 §3).
    served = _served_items(engine, viewer=Viewer.ADMIN, content_type=content_type)
    walked = served if limit_episodes is None else served[: max(0, limit_episodes)]
    spec = index_spec_of(content_type)
    chunk_outcomes: collections.Counter[str] = collections.Counter()
    for item_id, natural_id, source in walked:
        stats.episodes += 1
        holder, held = _chunk_leases(engine, natural_id, source)
        try:
            with engine.connect() as raw:
                conn = raw.execution_options(isolation_level="REPEATABLE READ")
                with conn.begin():
                    all_rows = item_docs_from_rows(
                        conn, item_id, target_tokens=target_tokens, overlap_tokens=overlap_tokens
                    )
                    # Every walked item's, skipped or not: a chunk row lost or never written (an
                    # import that could not read the item's transcript file) is written again.
                    # The chunks serve the transcript reads, so the spec does not narrow them.
                    chunk_outcomes[_write_chunks(conn, item_id, all_rows, holder, held)] += 1
                    rows = rows_by_spec(all_rows, spec)
                    live.update(
                        key
                        for doc_id, _t, meta in rows
                        if (key := embedding_key(doc_id, meta, natural_id)) is not None
                    )
                    fingerprint = _episode_fingerprint(rows, model_id)
                    if (
                        not fresh
                        and stored.get(natural_id) == fingerprint
                        and _rows_present(rows, natural_id, present)
                    ):
                        for doc_id, _text, meta in rows:
                            index_metadata[doc_id] = {k: v for k, v in meta.items() if k != "text"}
                        stats.episodes_skipped_unchanged += 1
                        continue
                    lookups = item_lookups(conn, rows, natural_id, model_id)
                    grounding_text, grounding = _stage_hooks.insight_grounding_from_rows(
                        conn, item_id
                    )
            vectors = item_vectors(engine, lookups, embed_batch)
        finally:
            if holder:
                leases.release(engine, holder)
        if backbone_changed_relpaths is not None:
            relpath = next((m.get("source_metadata_relative_path") for _, _, m in all_rows), None)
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
        writer, engine, model_id, embed_batch, index_metadata, fresh
    )
    stats.aux += storyline_added
    stats.stale_rows_pruned += pending.save(prune=not clear_requested)
    _save_storyline_fingerprints(engine, model_id, storyline_fps)
    stats.stale_rows_pruned += _prune_orphaned_storylines(
        writer.backend, storyline_ids, clear_requested
    )
    indexed = set().union(*present.values())
    gone = (
        set()
        if limit_episodes is not None
        else (set(stored) | indexed) - {n for _, n, _s in served}
    )
    stats.stale_rows_pruned += _withdraw(writer, engine, model_id, gone, clear_requested)
    if limit_episodes is None:
        live.update((STORYLINE, doc_id) for doc_id in storyline_ids)
    # The rehearsal measures the walk at prod's size (database, 2026-11-29): the key set the sweep
    # holds, and the process's peak RSS (``ru_maxrss`` is KiB on Linux, where the pipeline runs).
    logger.info("two-tier index (rows): search chunks by item %s", dict(chunk_outcomes))
    logger.info(
        "two-tier index (rows): walked %d item(s); %d current vector key(s); peak RSS %d MiB",
        stats.episodes,
        len(live),
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    )

    # The walk has embedded everything it will: give the model back before compact and the index
    # creation, which held it until now (batch 5 row 48). The news build loads it again if it
    # has new texts.
    embedding_loader.release_embedding_models()
    _finalize_index_build(
        writer.backend,
        lance_path,
        clear_requested=clear_requested,
        pre_existing_tiers=pre_existing_tiers,
        overwritten_tiers=writer.overwritten_tiers,
        index_metadata=index_metadata,
        model_id=model_id,
    )
    if limit_episodes is None:
        # The serving path's interest index as a row, from the KG rows just indexed (canonical
        # ids, M1); a limited walk has not seen every item, so it leaves the stored map alone.
        store_interest_index(engine, build_interest_index(index_metadata.kg_entries))
        # The host facts a scoped graph reads, built here so no request runs their whole-corpus
        # statement under corpus_ro's 5 s cap (database, 2026-12-08); same reason to skip a limit.
        # A failure keeps the stored row and must not cost the nightly its news index.
        from podcast_scraper.search.scoped_graph import store_host_facts

        try:
            store_host_facts(engine, Path(corpus_dir))
        except Exception:
            logger.warning(
                "two-tier index (rows): host facts not stored; the stored row stays", exc_info=True
            )
    return stats, writer.backend, (live if limit_episodes is None else None), started


def config_build_settings(cfg: Any) -> Dict[str, Any]:
    """The build's model, chunk sizes and upsert batch from one ``Config``: what ``index_corpus``
    and ``index-two-tier`` both pass (plan row 22, H3), so one index is never built with the
    configured chunker by one and the field defaults by the other. A chunk id names a span cut
    with these sizes, so two builds that differ also differ in every ``search_chunks`` row."""
    return {
        "model_id": cfg.vector_embedding_model,
        "target_tokens": cfg.vector_chunk_size_tokens,
        "overlap_tokens": cfg.vector_chunk_overlap_tokens,
        "upsert_batch_size": cfg.vector_upsert_batch_size,
    }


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
