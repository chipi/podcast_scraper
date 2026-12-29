"""From-corpus two-tier indexer (RFC-090 / wire-live follow-up B).

Builds the two-tier LanceDB index (#855) directly from corpus artifacts, so a
**fresh** corpus becomes hybrid-searchable without first having a legacy index to
migrate (#858). It reuses the proven indexer extraction —
``discover_metadata_files`` → ``_collect_docs_for_episode`` — which already yields
insight rows and timestamped transcript chunks, then re-embeds the text and upserts
into the ``insight`` (Tier 2) and ``segment`` (Tier 1) tables.

Relationship to the (now-retired) migration (#858): the migration was the fast path
for a corpus that already had a legacy index (it reused those embeddings verbatim);
this indexer is the native path for corpora that don't. Both produce the same
two-tier layout the live hybrid search (RFC-090 Phase 2) reads. Unlike the migration,
this path **populates insight↔segment links** (``linked_insight_ids`` /
``source_segment_id``) from the gi.json ``SUPPORTED_BY`` edges + quote timestamps, so
the compound-result path (``dedup``) actually fires on a natively-built index. The
migration left them empty (it had no edges to supply), so compounds need a native
(re)index.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    cast,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
)

from .. import config as _config, config_constants as _config_constants, stage_hooks as _stage_hooks
from ..providers.ml import embedding_loader
from .backend import AuxDocument, InsightDocument, SegmentDocument
from .backends.lancedb_backend import lance_index_is_stale, LanceDBBackend
from .corpus_scope import (
    discover_metadata_files,
    episode_root_from_metadata_path,
    index_fingerprint_scope_key,
)
from .groupings import STORYLINE_DOC_TYPE, storyline_index_rows
from .indexer import _collect_docs_for_episode, _load_metadata_file, chunked_bodies
from .interest_index import build_interest_index, KG_DOC_TYPES, write_interest_index
from .segments import link_insights_to_segments, link_insights_to_segments_by_text

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# The config's chunk sizes, which the pipeline's build passes (indexer.index_corpus): a build that
# passes none (the index-two-tier CLI, the m0002 / m0004 migrations) cuts the same spans, so each
# chunk:<scope>:<n> id names one span whichever build last wrote the index. These were 256 / 32.
DEFAULT_TARGET_TOKENS: int = _config.Config.model_fields["vector_chunk_size_tokens"].default
DEFAULT_OVERLAP_TOKENS: int = _config.Config.model_fields["vector_chunk_overlap_tokens"].default
# Rows accumulated (across episodes) before a tier is flushed in one merge_insert.
# Each flush = one LanceDB transaction (data file + version), so this trades peak
# memory for fewer fragments: ~total_rows/batch transactions per tier instead of
# one-per-document. 512 keeps buffers small (<~1MB/tier at 384-dim) while collapsing
# a 99-episode corpus's thousands of docs into tens of transactions. Single source of
# truth in config_constants so the Config field + profiles share the same default.
DEFAULT_UPSERT_BATCH_SIZE = _config_constants.DEFAULT_VECTOR_UPSERT_BATCH_SIZE

#: An INCREMENTAL build saves its progress every this many re-embedded episodes:
#: flush every buffer, prune the superseded rows of the episodes done so far, persist their
#: fingerprints. Fingerprints used to be written only at the very end, so an update killed by its
#: time limit recorded none of its work and the next run re-embedded all of it again — on prod
#: 2026-10-07 the backlog grew to 367 episodes and search stayed stale. Override with
#: ``PODCAST_INDEX_CHECKPOINT_EPISODES``.
DEFAULT_CHECKPOINT_EPISODES = 25


def _sync_search_chunks(
    episode_root: Path, meta_path: Path, doc: Dict[str, Any], rows: List[Any]
) -> None:
    """The episode's transcript chunks as ``search_chunks`` rows (``db.search_chunks_writer``);
    nothing without a pipeline database, and never stops the build."""
    from podcast_scraper.db.settings import pipeline_is_configured

    if not pipeline_is_configured():
        return
    try:
        from podcast_scraper.db.search_chunks_writer import sync_episode_chunks
        from podcast_scraper.languages import episode_language

        sync_episode_chunks(
            doc, chunked_bodies(episode_root, meta_path, doc, rows), episode_language(dict(doc))
        )
    except Exception:  # noqa: BLE001 - only the strict setting fails the build
        from podcast_scraper.db.search_chunks_writer import _strict

        if _strict():
            raise
        logger.warning("search chunks failed for %s", meta_path, exc_info=True)


def import_search_chunks(
    conn: Any,
    corpus_dir: str | Path,
    *,
    target_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
) -> Counter:
    """Every servable episode's transcript chunks as ``search_chunks`` rows, in the caller's
    transaction (``conn``), as the index build writes them: the build's walk and chunker, so the
    same ``chunk:<scope>:<n>`` ids, and no embedding and no LanceDB read. The cut-over's import
    calls it after ``import_corpus`` (hydration reads rows only, r-search slice 3); a dry run
    rolls both back. ``target_tokens`` and ``overlap_tokens`` must be the build's, or each id
    names another span of the body: they default to the config's ``vector_chunk_size_tokens``
    and ``vector_chunk_overlap_tokens``, which the pipeline's build (``indexer.index_corpus``)
    uses, not this module's defaults. Leases are the caller's. Returns the episodes per outcome:
    ``written``, ``unchanged``, ``stale`` (a body with no served document of that text; its
    chunks left out), ``no_item_row`` and ``refused`` (no item key, or a span outside its
    document)."""
    from sqlalchemy import select

    from podcast_scraper.db.corpus_keys import item_natural_id, KeyNotDerivable
    from podcast_scraper.db.schema import content_items
    from podcast_scraper.db.search_chunks_writer import chunk_rows, replace_item_chunks
    from podcast_scraper.languages import episode_language

    fields = _config.Config.model_fields
    if target_tokens is None:
        target_tokens = int(fields["vector_chunk_size_tokens"].default)
    if overlap_tokens is None:
        overlap_tokens = int(fields["vector_chunk_overlap_tokens"].default)
    out = Path(corpus_dir)
    report: Counter = Counter()
    for meta_path, doc in _servable_docs(discover_metadata_files(out), {}, set(), set()):
        try:
            natural_id = item_natural_id(doc)
        except KeyNotDerivable:
            report["refused"] += 1
            continue
        item_id = conn.execute(
            select(content_items.c.item_id).where(content_items.c.natural_id == natural_id)
        ).scalar_one_or_none()
        if item_id is None:
            report["no_item_row"] += 1
            continue
        try:
            meta_rel = meta_path.resolve().relative_to(out.resolve()).as_posix()
        except ValueError:
            # A symlink out of the corpus: one refused episode, not a failed import.
            report["refused"] += 1
            continue
        episode_root = episode_root_from_metadata_path(meta_path)
        rows = _collect_docs_for_episode(
            episode_root,
            meta_path,
            doc,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            metadata_relative_path=meta_rel,
        )
        bodies = chunked_bodies(episode_root, meta_path, doc, rows)
        try:
            chunks, stale = chunk_rows(conn, item_id, bodies, episode_language(dict(doc)))
        except ValueError:
            report["refused"] += 1
            continue
        changed = replace_item_chunks(conn, item_id, chunks)
        report["stale" if stale else "written" if changed else "unchanged"] += 1
    return report


def _checkpoint_every() -> int:
    raw = os.environ.get("PODCAST_INDEX_CHECKPOINT_EPISODES", "").strip()
    try:
        value = int(raw) if raw else DEFAULT_CHECKPOINT_EPISODES
    except ValueError:
        return DEFAULT_CHECKPOINT_EPISODES
    return value if value > 0 else DEFAULT_CHECKPOINT_EPISODES


# Non-tiered corpus surfaces indexed into the aux tier for full coverage.
# 2026-07-22: added ``episode_title`` / ``episode_description`` /
# ``summary_short`` (episode-level metadata surfaces from indexer.py) so the
# rows land in the aux table instead of being dropped by the else branch.
_AUX_DOC_TYPES = frozenset(
    {
        "kg_entity",
        "kg_topic",
        STORYLINE_DOC_TYPE,
        "quote",
        "summary",
        "episode_title",
        "episode_description",
        "summary_short",
    }
)


# D8: per-episode content fingerprints let an incremental reindex skip re-embedding UNCHANGED
# episodes (embedding is the O(N) cost; upsert-merge-on-id is idempotent for storage but was not
# for compute). Persisted next to the lance index. Bump ``_FP_SCHEMA_VERSION`` whenever the row
# construction / chunking changes so every fingerprint invalidates and the next build re-embeds all.
_EPISODE_FINGERPRINTS_FILENAME = "episode_fingerprints.json"
_FP_SCHEMA_VERSION = 1


@dataclass
class TwoTierIndexStats:
    """Counts from a from-corpus two-tier index build."""

    episodes: int = 0
    segments: int = 0
    insights: int = 0
    aux: int = 0
    linked: int = 0
    # D8: episodes whose content fingerprint matched the last build → embed+upsert skipped.
    episodes_skipped_unchanged: int = 0
    # RFC-118: episodes the backbone delta called UNCHANGED but the index fingerprint
    # re-embedded anyway. Nonzero = the two "what changed" definitions drifted (or the
    # embedding model changed, which only the index fingerprint tracks). Observational —
    # the index-level skip stays authoritative.
    backbone_disagreements: int = 0
    # #1969: derived rows removed because they belonged to a run this episode has superseded.
    # Nonzero on an incremental build means the corpus had reprocessed episodes whose old
    # content-keyed rows were still being served by search.
    stale_rows_pruned: int = 0
    # The rows build only: ``embeddings`` rows deleted because a re-indexed item no longer has
    # their object (a dropped chunk or bullet).
    stale_vectors_deleted: int = 0


def _dedupe_rows_by_id(tier: str, buf: List) -> None:
    """Drop duplicate-id rows from a flush buffer in place (last row wins), loudly.

    LanceDB's merge_insert REFUSES a batch where two source rows share one target id
    ("Ambiguous merge inserts are prohibited") — and that refusal aborted the ENTIRE corpus
    reindex on 2026-08-26: one KG artifact carried a person node twice ("<First> <Last>" /
    "<First> <Last>)", same slug) and ``episodes_scanned`` read 0 for all 678 episodes. A
    duplicate row is the artifact's defect to log; it is never a reason to lose everyone
    else's index refresh.
    """
    seen: Dict[str, int] = {}
    for pos, row in enumerate(buf):
        rid = str(getattr(row, "id", pos))
        if rid in seen:
            logger.warning(
                "two-tier %s flush: duplicate row id %r (keeping last) — artifact-level "
                "duplicate; check the episode's kg/gi artifact",
                tier,
                rid,
            )
        seen[rid] = pos
    if len(seen) != len(buf):
        buf[:] = [buf[pos] for pos in sorted(seen.values())]


def _embed(text: str, model_id: str, *, allow_download: bool) -> List[float]:
    cfg = _config.Config()
    vec = embedding_loader.encode(
        text,
        model_id,
        return_numpy=False,
        allow_download=allow_download,
        remote_endpoint=cfg.vector_embedding_endpoint,
        provider=cfg.vector_embedding_provider,
    )
    return [float(x) for x in cast(List[float], vec)]


def _embed_many(
    texts: List[str], model_id: str, *, allow_download: bool, batch_size: int = 64
) -> Any:
    """``texts`` in one encode call, as a float32 array of shape ``(len(texts), dim)``: the news
    tables' batch form of :func:`_embed`, whose per-row Python float lists cost about 12 KB a row
    against 1.5 KB as float32 (rhx, 2026-12-22: 113,223 news rows held 2.5 GiB before the write)."""
    import numpy as np

    cfg = _config.Config()
    vecs = embedding_loader.encode(
        list(texts),
        model_id,
        return_numpy=True,
        batch_size=batch_size,
        allow_download=allow_download,
        remote_endpoint=cfg.vector_embedding_endpoint,
        provider=cfg.vector_embedding_provider,
    )
    arr = np.asarray(vecs, dtype=np.float32)
    return arr.reshape(len(texts), -1)


def _episode_fingerprint(rows: List[Tuple[str, str, dict]], model_id: str) -> str:
    """Content hash of an episode's embeddable rows (D8).

    Hashes the exact ``(doc_id, text)`` pairs that would be embedded, plus ``model_id`` +
    ``_FP_SCHEMA_VERSION`` — so any change to embedded content, the embedding model, or the row
    construction changes the hash and forces a re-embed. Order-independent (rows are sorted).

    An insight's ``grounding_confidence`` is not hashed: 3,549 of prod's 4,089 GI files carry one
    (2026-11-25), so hashing it would re-embed nearly the whole corpus on the next build. A row
    re-embedded for any other reason stores it (the operator, 2026-11-25).
    """
    h = hashlib.sha256()
    h.update(f"v{_FP_SCHEMA_VERSION}\x1f{model_id}".encode("utf-8"))
    for doc_id, text, _meta in sorted(rows, key=lambda r: str(r[0])):
        h.update(b"\x1e")
        h.update(str(doc_id).encode("utf-8"))
        h.update(b"\x1f")
        h.update(str(text).encode("utf-8"))
    return h.hexdigest()


def _grounding_confidence(meta: dict) -> float:
    """An insight row's grounding confidence; 0.0 when its GI node carries none."""
    value = meta.get("grounding_confidence")
    return float(value) if value is not None else 0.0


def _episode_scope_key(rows: List[Tuple[str, str, dict]], doc: dict) -> Optional[str]:
    """Stable per-episode fingerprint key: ``index_fingerprint_scope_key(feed_id, episode_id)``.

    Resolves ``(feed_id, episode_id)`` from the embeddable rows' meta (each carries them), falling
    back to the loaded episode metadata. ``None`` when no episode_id is resolvable (never skip).
    """
    for _doc_id, _text, meta in rows:
        eid = meta.get("episode_id")
        if isinstance(eid, str) and eid:
            return index_fingerprint_scope_key(meta.get("feed_id"), eid)
    ep = doc.get("episode") if isinstance(doc, dict) else None
    if isinstance(ep, dict):
        eid = ep.get("episode_id")
        if isinstance(eid, str) and eid:
            return index_fingerprint_scope_key(ep.get("feed_id"), eid)
    return None


def _fingerprints_path(lance_path: Path | str) -> Path:
    return Path(lance_path).parent / _EPISODE_FINGERPRINTS_FILENAME


def _load_episode_fingerprints(lance_path: Path | str) -> Dict[str, str]:
    """Load ``{scope_key: fingerprint}`` from the sidecar next to the index; ``{}`` if absent."""
    try:
        data = json.loads(_fingerprints_path(lance_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    fps = data.get("fingerprints") if isinstance(data, dict) else None
    return {str(k): str(v) for k, v in fps.items()} if isinstance(fps, dict) else {}


def _write_episode_fingerprints(lance_path: Path | str, fps: Dict[str, str]) -> None:
    """Atomically persist the fingerprints sidecar (temp + rename). Non-fatal on failure."""
    p = _fingerprints_path(lance_path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(
            json.dumps({"schema": _FP_SCHEMA_VERSION, "fingerprints": fps}, sort_keys=True),
            encoding="utf-8",
        )
        tmp.replace(p)
    except OSError as exc:  # a fingerprint-write hiccup must never fail the index build
        logger.warning("could not write %s: %s", p, exc)


def _fingerprint_skip_unchanged(
    rows: List[Tuple[str, str, dict]],
    doc: dict,
    model_id: str,
    stored_fps: Dict[str, str],
    result_fps: Dict[str, str],
    clear_requested: bool,
    index_metadata: Dict[str, dict],
) -> bool:
    """D8: decide whether this episode is UNCHANGED and can skip embed+upsert.

    Records the episode's current fingerprint in ``result_fps`` (so it carries forward), and when
    skipping, populates ``index_metadata`` (cheap, no embed) so the rewritten metadata.json sidecar
    stays complete. Returns True only when a prior fingerprint matches and it is not a full rebuild.
    """
    fp = _episode_fingerprint(rows, model_id)
    scope_key = _episode_scope_key(rows, doc)
    if not scope_key:
        return False  # no stable key → always (re)embed
    result_fps[scope_key] = fp
    if clear_requested or stored_fps.get(scope_key) != fp:
        return False
    for doc_id, _text, meta in rows:
        index_metadata[doc_id] = {k: v for k, v in meta.items() if k != "text"}
    return True


def _plan_reindex_clear(lance_path: Path, drop_existing: bool) -> Tuple[str, set]:
    """Decide whether a full/stale reindex must clear prior data, and snapshot which tier
    tables already exist so untouched ones can be MVCC-emptied at the end (#1206).

    Returns ``(reason, pre_existing_tiers)``; ``reason`` is empty when no clear is needed.
    A *full* reindex (``drop_existing``) or a schema bump (a stale index) must not inherit
    prior rows — but this replaces the old ``rmtree`` (which stranded in-flight api reads
    with ``Not found``) with an MVCC clear driven by the caller.
    """
    if drop_existing and lance_path.exists():
        reason = "Full reindex"
    elif lance_index_is_stale(lance_path):
        reason = "Stale-schema reindex"
    else:
        return "", set()
    try:
        pre_existing = set(LanceDBBackend(str(lance_path)).existing_tier_tables())
    except Exception:  # noqa: BLE001 - unreadable/absent index just means nothing to clear
        pre_existing = set()
    return reason, pre_existing


def _finalize_reindex_clear(
    lance_path: Path,
    backend: Optional[LanceDBBackend],
    pre_existing_tiers: set,
    overwritten_tiers: set,
) -> None:
    """MVCC-empty any pre-existing tier that received no rows this build, so its stale rows
    don't survive the reindex "clear" (#1206 — rmtree parity without stranding readers).

    Uses the build's own backend when one was created; otherwise (empty new corpus, nothing
    flushed) opens a bare backend just to clear, and drops the now-stale doc_id sidecar.
    """
    # Expand each overwritten LOGICAL tier to the PHYSICAL tables that write actually replaced.
    # `segment` and `segment_nonen` are written by one call (the backend splits by language), so
    # subtracting the logical name alone left `segment_nonen` looking never-written — and this
    # sweep then emptied it, in the same build that had just populated it. The rows existed only
    # until finalize, which made non-English content unsearchable on every corpus that already
    # had an index, while a first-ever build (this sweep does not run) looked correct.
    written = {
        physical
        for tier in overwritten_tiers
        for physical in LanceDBBackend.physical_tiers_written_with(tier)
    }
    stale_tiers = pre_existing_tiers - written
    if stale_tiers:
        cleanup_backend = backend or LanceDBBackend(str(lance_path))
        for tier in sorted(stale_tiers):
            cleanup_backend.clear_tier_mvcc(tier)
    if backend is None:
        lance_path.parent.joinpath("metadata.json").unlink(missing_ok=True)


def _mark_reindexed(doc: dict, reindexed_episode_ids: set, clear_requested: bool) -> None:
    """Note that this episode is being (re)indexed on an INCREMENTAL build (#1969).

    Its previous run's derived rows are content-keyed, so the upsert-on-id will not overwrite
    them; ``_prune_superseded_rows`` removes them once every batch has been flushed.

    A full/stale reindex needs none of this — ``replace`` clears the tables — so the guard lives
    here rather than at the call site, keeping ``build_two_tier_index`` under the complexity gate.
    """
    if clear_requested:
        return
    episode_id = (doc.get("episode") or {}).get("episode_id")
    if episode_id:
        reindexed_episode_ids.add(str(episode_id))


#: Fingerprint scope key for the corpus's storyline row set. Not an episode, so it cannot collide
#: with `index_fingerprint_scope_key(feed_id, episode_id)` output.
_STORYLINE_FP_KEY = "::storylines"


def _append_storyline_rows(
    corpus_root: Path,
    aux_buf: List[AuxDocument],
    index_metadata: Dict[str, Dict[str, object]],
    model_id: str,
    *,
    allow_download: bool,
    stored_fps: Dict[str, str],
    result_fps: Dict[str, str],
    clear_requested: bool,
) -> Tuple[int, set]:
    """Append the corpus's storyline rows to the aux buffer; return how many were added.

    A storyline (theme cluster) is a set of topics that recur together across the corpus. It is not
    a property of any single episode, so unlike ``kg_topic`` / ``kg_entity`` it gets exactly ONE
    row, with no ``episode_id``. That is also what keeps it safe: ``_record_emitted_ids`` skips
    falsy episode ids and ``_prune_superseded_rows`` deletes per episode, so a corpus row is never
    a prune candidate. Re-emitting the same ids on an incremental run upserts by id.

    Emitted unconditionally rather than behind the per-episode fingerprint skip: there are tens of
    these in a corpus, so the embed cost is trivial, and a storyline can change when ANY episode's
    topics change — no single episode fingerprint would tell us it had.
    """
    rows = storyline_index_rows(corpus_root)
    ids = {doc_id for doc_id, _t, _m in rows}
    for doc_id, text, meta in rows:
        index_metadata[doc_id] = {k: v for k, v in meta.items() if k != "text"}

    # FINGERPRINT the whole storyline set, exactly as an episode's rows are fingerprinted.
    #
    # Emitting unconditionally looked free — tens of rows, trivial embed cost — but it is not: an
    # append forces the final flush to open the backend, and `_finalize_index_build` then rebuilds
    # the FTS index on ALL THREE tables, rebuilds the vector index and compacts, on every build.
    # That turned a nightly where every episode fingerprint-skipped (backend never opened, nothing
    # finalized) into a full finalize over the whole corpus (review, 2026-09-17).
    #
    # A set-level fingerprint keeps the "any episode's topics can change a storyline" argument
    # intact — the artifact changing is exactly what changes this hash — while restoring the no-op.
    fp = _episode_fingerprint(rows, model_id)
    result_fps[_STORYLINE_FP_KEY] = fp
    if not clear_requested and stored_fps.get(_STORYLINE_FP_KEY) == fp:
        logger.debug("storylines unchanged (%d row(s)) — skipping embed", len(rows))
        return 0, ids

    aux_buf.extend(
        storyline_documents(
            rows, lambda _doc_id, text, _meta: _embed(text, model_id, allow_download=allow_download)
        )
    )
    if rows:
        logger.info("indexed %d storyline row(s)", len(rows))
    return len(rows), ids


def storyline_documents(rows: List[Tuple[str, str, dict]], vector: "Vector") -> List[AuxDocument]:
    """The storyline rows as aux documents: one corpus-wide row each, no ``episode_id``."""
    return [
        AuxDocument(
            id=doc_id,
            text=text,
            show_id="",
            episode_id="",
            doc_type=str(meta["doc_type"]),
            publish_date=None,
            source_id=meta.get("source_id"),
            embedding=vector(doc_id, text, meta),
        )
        for doc_id, text, meta in rows
    ]


def _record_emitted_ids(
    tier: str,
    buf: List,
    reindexed_episode_ids: set,
    emitted_ids: Dict[str, Dict[str, set]],
) -> None:
    """Record the ids this build wrote, so the end-of-build prune knows what to KEEP (#1969).

    Only tracks re-indexed episodes, so it stays small — a nightly touches a handful. Tracking
    every episode would hold ~150k ids for a full corpus to no purpose.
    """
    for row in buf:
        episode_id = getattr(row, "episode_id", None)
        if episode_id and episode_id in reindexed_episode_ids:
            emitted_ids[tier].setdefault(episode_id, set()).add(row.id)


def _prune_orphaned_storylines(
    backend: Optional[LanceDBBackend], storyline_ids: set, clear_requested: bool
) -> int:
    """Remove storyline rows this build did not emit.

    ``thc:`` ids are label-derived, so relabelling or re-anchoring a theme cluster mints a NEW id
    and leaves its predecessor in the index. The per-episode prune cannot reach those rows: its
    predicate is scoped to an ``episode_id`` and a corpus row has none. The pipeline path is always
    incremental, so without this the orphans accumulate on every enrichment rerun and keep
    surfacing in search (review, 2026-09-17).

    Skipped when ``storyline_ids`` is empty: a corpus whose artifact is missing or unreadable must
    not have its existing storyline rows deleted by a build that simply could not see them. A
    genuinely emptied artifact is handled by the read-time drop instead.
    """
    if backend is None or not storyline_ids or clear_requested:
        return 0
    return backend.prune_rows_by_doc_type("aux", STORYLINE_DOC_TYPE, storyline_ids)


def _prune_superseded_rows(
    backend: Optional[LanceDBBackend],
    emitted_ids: Dict[str, Dict[str, set]],
    reindexed_episode_ids: set,
    clear_requested: bool,
) -> int:
    """Drop rows left behind by runs the re-indexed episodes have superseded (#1969).

    Called LAST in a build, deliberately. Per-episode rows are overwritten by id, but derived rows
    (insight / quote / kg_topic / kg_entity) are content-keyed, so a reprocessed episode's new rows
    land BESIDE the old ones rather than replacing them, and nothing removed the old ones.

    Deferring to the end is what makes it correct: an episode's rows can straddle flush batches, so
    pruning after the first batch would delete rows this same build is about to write in the
    second.

    Never called for a full/stale reindex — ``replace`` already cleared those tables.
    """
    if clear_requested or backend is None or not reindexed_episode_ids:
        return 0
    pruned = 0
    refused = 0
    for tier, by_episode in emitted_ids.items():
        for episode_id, keep in by_episode.items():
            if not keep:
                # Never prune an episode this build emitted nothing for — that would delete a
                # healthy episode's rows on the strength of an empty buffer.
                continue
            # ...and never prune on the strength of a PARTIAL buffer either. The empty-buffer
            # guard above was not enough: a build that read a half-written gi.json emits a few
            # rows for the episode, and pruning to that set DELETES the healthy rows it failed to
            # re-emit. Measured on prod 2026-09-26: two episodes had been cut to 2 insights and
            # 2 quotes (from 41 and 65), with kg_topic removed outright, and the fingerprint
            # written as current — so every later incremental build skipped them and the loss was
            # invisible. Deleting MORE than we keep is that signature; a genuine reprocess that
            # really shrank an episode that much is rare enough to be worth a loud log and a
            # deliberate full rebuild (which bypasses this path via ``clear_requested``).
            existing = backend.count_episode_rows(tier, episode_id)
            # The count INCLUDES the rows this build just wrote (pruning runs last), and a reprocess
            # gives content-keyed rows all-new ids, so an episode that kept its size reads as
            # "emitted 55, indexed 111". Compared with that total, every reprocess that did not grow
            # an episode was refused and its superseded rows stayed searchable beside the new ones:
            # 30 of 32 refusals on prod, 2026-10-03..10-11 (#2187 backfill). The partial-artifact
            # signature is the build keeping fewer than half of the rows it REPLACES.
            previous = existing - len(keep)
            if existing and len(keep) * 2 < previous:
                refused += 1
                logger.warning(
                    "two-tier index: REFUSING to prune tier=%s episode_id=%s — this build emitted "
                    "%d row(s) but %d are indexed, so pruning would delete %d. That is the "
                    "partial-artifact signature, not a superseded run. Stale rows may remain; "
                    "re-run with a full rebuild if this episode really did shrink (#2158).",
                    tier,
                    episode_id,
                    len(keep),
                    existing,
                    existing - len(keep),
                )
                continue
            pruned += backend.prune_episode_rows(tier, episode_id, keep)
    if refused:
        logger.warning(
            "two-tier index: refused %d partial-emission prune(s) — see the per-episode warnings",
            refused,
        )
    if pruned:
        logger.info(
            "two-tier index: pruned %d stale row(s) from superseded runs across %d "
            "re-indexed episode(s) (#1969)",
            pruned,
            len(reindexed_episode_ids),
        )
    return pruned


class _ProgressCheckpointer:
    """Saves an incremental build's progress every ``every`` re-embedded episodes.

    ``tick`` is called BETWEEN episodes, after one was fully buffered. Once every buffer is
    flushed, each walked episode's rows are all written, so its emitted-id set is complete and the
    prune the end of the build runs (#1969, with its partial-emission guard) is correct for it now;
    those episodes are then forgotten so the final prune does not repeat them. The fingerprints
    written are the last build's, updated with every episode walked so far — so a build killed
    after this point does not redo that work. Episodes that left the corpus drop out at the final
    write, as before.

    Disabled for a full/stale rebuild (tables are cleared at the end; it cannot be resumed) and
    for a limited walk (which never writes fingerprints).
    """

    def __init__(
        self,
        *,
        enabled: bool,
        every: int,
        flushes: Tuple[Callable[[], None], ...],
        prune: Callable[[], int],
        reindexed_episode_ids: set,
        emitted_ids: Dict[str, Dict[str, set]],
        save: Callable[[], None],
    ) -> None:
        self.enabled = enabled
        self.every = every
        self._flushes = flushes
        self._prune = prune
        self._reindexed = reindexed_episode_ids
        self._emitted = emitted_ids
        self._save = save
        self._since = 0

    def tick(self, episodes_walked: int) -> int:
        """Count one episode; at the interval, flush + prune + save. Returns rows pruned."""
        if not self.enabled:
            return 0
        self._since += 1
        if self._since < self.every:
            return 0
        self._since = 0
        for flush in self._flushes:
            flush()
        pruned = self._prune()
        self._reindexed.clear()
        for by_episode in self._emitted.values():
            by_episode.clear()
        self._save()
        logger.info(
            "two-tier index: checkpoint — %d episode(s) walked, progress saved", episodes_walked
        )
        return pruned


#: An index row's vector: ``(doc_id, text, meta)`` -> its embedding.
Vector = Callable[[str, str, dict], List[float]]


def _episode_documents(
    rows: List[Tuple[str, str, dict]],
    vector: Vector,
    grounding_text: Dict[str, str],
    grounding: Dict[str, Tuple[float, Optional[float]]],
    index_metadata: "Dict[str, dict] | IndexMetadataSink",
) -> Tuple[List[SegmentDocument], List[InsightDocument], List[AuxDocument], int]:
    """One episode's rows as the three tiers' documents, each insight linked to the segment that
    holds its grounding quote; returns them and how many insights were linked. The file build and
    the rows build both make their documents here, so only where the rows and vectors come from
    differs between them."""
    seg_docs: List[SegmentDocument] = []
    ins_docs: List[InsightDocument] = []
    aux_docs: List[AuxDocument] = []
    node_id_by_insight: Dict[str, Optional[str]] = {}
    for doc_id, text, meta in rows:
        # Strip the embedded chunk ``text``: the offset verifier reads only char_start/
        # char_end/doc_type/episode_id, and keeping ``text`` would re-duplicate the whole
        # transcript corpus into the sidecar JSON (the index-bloat class #1010 just fixed).
        index_metadata[doc_id] = {k: v for k, v in meta.items() if k != "text"}
        doc_type = meta.get("doc_type")
        if doc_type == "insight":
            ins_docs.append(
                InsightDocument(
                    id=doc_id,
                    text=text,
                    show_id=meta.get("feed_id") or "",
                    episode_id=meta.get("episode_id") or "",
                    entity_type="insight",
                    confidence=_grounding_confidence(meta),
                    derived=bool(meta.get("grounded")),
                    publish_date=meta.get("publish_date"),
                    source_id=meta.get("source_id"),
                    insight_type=meta.get("insight_type"),
                    embedding=vector(doc_id, text, meta),
                )
            )
            node_id_by_insight[doc_id] = meta.get("source_id")
        elif doc_type == "transcript":
            seg_docs.append(
                SegmentDocument(
                    id=doc_id,
                    text=text,
                    show_id=meta.get("feed_id") or "",
                    episode_id=meta.get("episode_id") or "",
                    start_time=float(meta.get("timestamp_start_ms") or 0.0) / 1000.0,
                    end_time=float(meta.get("timestamp_end_ms") or 0.0) / 1000.0,
                    publish_date=meta.get("publish_date"),
                    # S2.9: routes this chunk to `segments` or the vector-less
                    # `segments_nonen` tier, which drops the embedding.
                    language=meta.get("language"),
                    embedding=vector(doc_id, text, meta),
                )
            )
        elif doc_type in _AUX_DOC_TYPES:
            aux_docs.append(
                AuxDocument(
                    id=doc_id,
                    text=text,
                    show_id=meta.get("feed_id") or "",
                    episode_id=meta.get("episode_id") or "",
                    doc_type=doc_type,
                    publish_date=meta.get("publish_date"),
                    source_id=meta.get("source_id"),
                    embedding=vector(doc_id, text, meta),
                )
            )

    # Text-containment linking (verbatim grounding quotes) is the primary path —
    # it needs no segment timestamps, which the corpus often lacks. Fall back to
    # timestamp overlap for any insight whose quote text isn't found verbatim.
    text_quotes = [
        (ins.id, grounding_text[node_id])
        for ins in ins_docs
        if (node_id := node_id_by_insight.get(ins.id)) in grounding_text
    ]
    mapping = link_insights_to_segments_by_text(seg_docs, text_quotes)
    time_quotes = [
        (ins.id, *grounding[node_id])
        for ins in ins_docs
        if ins.id not in mapping and (node_id := node_id_by_insight.get(ins.id)) in grounding
    ]
    mapping.update(link_insights_to_segments(seg_docs, time_quotes))
    for ins in ins_docs:
        if ins.id in mapping:
            ins.source_segment_id = mapping[ins.id]
    return seg_docs, ins_docs, aux_docs, len(mapping)


class _TierWriter:
    """A build's cross-episode upsert buffers and the backend they flush into.

    Docs accumulate per tier and flush in one transaction once a buffer reaches ``batch`` (and
    once more at the end), so transaction count scales with total_rows/batch, not with document
    count. On a full/stale reindex the first flush of a tier ``overwrite``-replaces its table
    (MVCC clear-in-place, no rmtree — #1206); later flushes upsert into it, recording the ids
    each re-indexed episode emitted for the end-of-build prune (#1969).

    The backend is opened lazily, sized from the first vector (or ``embed_dim``), so a
    non-MiniLM model can't silently mismatch the schema and an empty corpus creates no index.
    """

    _CALLS = {
        "segment": ("replace_segments", "upsert_segments"),
        "insight": ("replace_insights", "upsert_insights"),
        "aux": ("replace_auxes", "upsert_auxes"),
    }

    def __init__(
        self,
        lance_path: str | Path,
        *,
        embed_dim: Optional[int],
        clear_requested: bool,
        batch: int,
        reindexed_episode_ids: set,
        emitted_ids: Dict[str, Dict[str, set]],
    ) -> None:
        self.lance_path = str(lance_path)
        self.embed_dim = embed_dim
        self.clear_requested = clear_requested
        self.batch = max(1, int(batch))
        self.reindexed_episode_ids = reindexed_episode_ids
        self.emitted_ids = emitted_ids
        self.backend: Optional[LanceDBBackend] = None
        self.overwritten_tiers: set[str] = set()
        self.buffers: Dict[str, List[Any]] = {tier: [] for tier in self._CALLS}

    def _ensure_backend(self, buf: List[Any]) -> LanceDBBackend:
        if self.backend is None:
            # A non-English segment carries no vector (the router drops it), so the size is the
            # first row's that has one, in any buffer: a segment flush of non-English rows only
            # would otherwise size every tier 0.
            rows = [*buf, *(r for b in self.buffers.values() for r in b)]
            vec_len = next((len(r.embedding) for r in rows if r.embedding), 0)
            self.backend = LanceDBBackend(self.lance_path, embed_dim=self.embed_dim or vec_len)
        return self.backend

    def open_existing(self) -> Optional[LanceDBBackend]:
        """The backend of the index already at ``lance_path``, sized as it was built, for a
        build that deletes rows without writing any; ``None`` when there is no index."""
        if self.backend is None and Path(self.lance_path).exists():
            meta = LanceDBBackend(self.lance_path).read_index_meta() or {}
            dim = self.embed_dim or meta.get("embed_dim")
            if dim:
                self.backend = LanceDBBackend(self.lance_path, embed_dim=int(dim))
        return self.backend

    def flush(self, tier: str) -> None:
        buf = self.buffers[tier]
        if not buf:
            return
        _dedupe_rows_by_id(tier, buf)
        backend = self._ensure_backend(buf)
        replace, upsert = self._CALLS[tier]
        if self.clear_requested and tier not in self.overwritten_tiers:
            getattr(backend, replace)(buf)
            self.overwritten_tiers.add(tier)
        else:
            getattr(backend, upsert)(buf)
            _record_emitted_ids(tier, buf, self.reindexed_episode_ids, self.emitted_ids)
        buf.clear()

    def flush_all(self) -> None:
        for tier in self._CALLS:
            self.flush(tier)

    def add(self, tier: str, docs: List[Any]) -> None:
        self.buffers[tier].extend(docs)
        if len(self.buffers[tier]) >= self.batch:
            self.flush(tier)


def _servable_docs(
    meta_paths: Iterable[Path], stored_fps: Dict[str, str], served: set, withheld: set
) -> Iterator[Tuple[Path, dict]]:
    """``(meta_path, doc)`` for every run that may be indexed; unservable runs are withheld.

    A run marked unusable (#2375, D-44) is hidden by the catalog, and without this the index kept
    serving it to search. Its stored fingerprint is forgotten, so it is embedded afresh if it ever
    becomes servable again (an unchanged fingerprint would otherwise skip it, leaving it out of
    search for good). Each episode is noted as ``served`` or ``withheld``, so rows are withdrawn
    only for an episode with no servable run in this build.

    Only podcast episodes are indexed here: another type's rows go in tables of their own
    (RFC-134 §9), so an item of another type is neither served nor withheld by this walk.
    """
    from ..content_types import is_wanted, PODCAST_ONLY
    from ..languages import episode_is_unusable

    for meta_path in meta_paths:
        doc = _load_metadata_file(meta_path)
        if not doc or not is_wanted(doc, PODCAST_ONLY):
            continue
        episode_id = (doc.get("episode") or {}).get("episode_id")
        if not episode_is_unusable(doc):
            if episode_id:
                served.add(episode_id)
            yield meta_path, doc
            continue
        if episode_id:
            withheld.add(episode_id)
            for key in [
                k for k in stored_fps if k == episode_id or k.endswith("\x1f" + episode_id)
            ]:
                stored_fps.pop(key, None)


def _prune_withheld(backend: Any, served: set, withheld: set, clear_requested: bool) -> int:
    """Delete every row of an episode no servable run of which was seen in this build."""
    from ..language_withdrawal import EPISODE_TIERS

    if clear_requested or backend is None:
        return 0
    removed = 0
    for episode_id in sorted(withheld - served):
        for tier in EPISODE_TIERS:
            removed += int(backend.prune_episode_rows(tier, episode_id, keep_ids=set()))
    if removed:
        logger.info("two-tier index: withdrew %d row(s) of unservable episode(s)", removed)
    return removed


def build_two_tier_index(
    corpus_dir: str | Path,
    lance_path: str | Path,
    *,
    model_id: str = DEFAULT_MODEL,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    embed_dim: Optional[int] = None,
    limit_episodes: Optional[int] = None,
    allow_download: bool = False,
    drop_existing: bool = False,
    upsert_batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    backbone_changed_relpaths: Optional[set] = None,
) -> TwoTierIndexStats:
    """Build the two-tier LanceDB index at *lance_path* from the corpus at *corpus_dir*.

    Walks episode metadata, extracts insight + transcript-chunk rows, embeds each with
    *model_id*, and upserts into the segment/insight tables (idempotent merge on id).
    ``embed_dim`` is derived from *model_id* when None (so a non-MiniLM model can't
    silently mismatch the schema). ``limit_episodes`` caps the walk. Returns counts.

    ``drop_existing=True`` removes any existing index first — a **full** reindex starts
    from a clean slate so per-document-upsert fragments can't accumulate across runs.
    Either way the index is compacted at the end (see ``LanceDBBackend.compact``), which
    bounds the **incremental** post-pipeline reindex too (it upserts new episodes into
    the existing index, then reclaims the fragments/versions that creates).
    """
    out = Path(corpus_dir)

    # A full/stale reindex clears prior data via LanceDB MVCC (never ``rmtree`` — #1206):
    # the first flush of each tier ``overwrite``-replaces its table in place, and any tier
    # that existed but gets no rows this build is MVCC-emptied at the end (see the helpers).
    clear_reason, pre_existing_tiers = _plan_reindex_clear(Path(lance_path), drop_existing)
    clear_requested = bool(clear_reason)
    if clear_requested:
        logger.info("%s: MVCC-clear (no rmtree) of LanceDB index at %s", clear_reason, lance_path)

    stats = TwoTierIndexStats()

    # D8: load prior per-episode fingerprints so an incremental build can skip re-embedding
    # UNCHANGED episodes. A full/stale reindex (clear_requested) ignores them, rebuilds every
    # episode, then rewrites a fresh sidecar. ``result_fps`` accumulates every walked episode's
    # current fingerprint (skipped + embedded) and replaces the file on success.
    stored_fps: Dict[str, str] = {} if clear_requested else _load_episode_fingerprints(lance_path)
    result_fps: Dict[str, str] = {}

    reindexed_episode_ids: set = set()
    # FAISS retirement (#1010) dropped the ``search/metadata.json`` sidecar (doc_id -> chunk
    # meta incl. char_start/char_end) that the GIL chunk-offset verifier and ``make
    # verify-gil-offsets-after-acceptance`` still read. Re-emit it from the same row meta we
    # already build, written next to the lance index (see search/gil_chunk_offset_verify.py).
    index_metadata: Dict[str, dict] = {}

    # #1969: ids this build emitted, per tier per episode, for episodes that were RE-indexed.
    # Only re-indexed episodes are tracked, so this stays small (a nightly touches a handful);
    # a full reindex records nothing because ``replace`` already clears the table.
    emitted_ids: Dict[str, Dict[str, set]] = {"segment": {}, "insight": {}, "aux": {}}
    writer = _TierWriter(
        lance_path,
        embed_dim=embed_dim,
        clear_requested=clear_requested,
        batch=upsert_batch_size,
        reindexed_episode_ids=reindexed_episode_ids,
        emitted_ids=emitted_ids,
    )

    def _vector(_doc_id: str, text: str, _meta: dict) -> List[float]:
        return _embed(text, model_id, allow_download=allow_download)

    # Saves progress every N re-embedded episodes on an incremental full walk (see the class).
    checkpointer = _ProgressCheckpointer(
        enabled=not clear_requested and limit_episodes is None,
        every=_checkpoint_every(),
        flushes=(writer.flush_all,),
        prune=lambda: _prune_superseded_rows(
            writer.backend, emitted_ids, reindexed_episode_ids, clear_requested
        ),
        reindexed_episode_ids=reindexed_episode_ids,
        emitted_ids=emitted_ids,
        save=lambda: _write_episode_fingerprints(lance_path, {**stored_fps, **result_fps}),
    )

    served_ids: set = set()
    withheld_ids: set = set()
    # Every item: an unusable one is withheld, its rows withdrawn (``_servable_docs``).
    servable = _servable_docs(
        discover_metadata_files(out, include_unserved=True), stored_fps, served_ids, withheld_ids
    )
    for meta_path, doc in servable:
        if limit_episodes is not None and stats.episodes >= limit_episodes:
            break
        stats.episodes += 1
        episode_root = episode_root_from_metadata_path(meta_path)
        meta_rel = meta_path.resolve().relative_to(out.resolve()).as_posix()
        rows = _collect_docs_for_episode(
            episode_root,
            meta_path,
            doc,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
            metadata_relative_path=meta_rel,
        )
        # r-search: its chunks as search_chunks rows, an unchanged episode's too (a no-op when the
        # stored rows match), before the skip below.
        _sync_search_chunks(episode_root, meta_path, doc, rows)
        # D8: skip re-embedding an UNCHANGED episode. ``_collect_docs_for_episode`` above is cheap;
        # ``_embed`` below is the O(N) cost. If the episode's content fingerprint matches the last
        # build, its rows are already embedded+upserted (merge on id) — skip embed+upsert.
        if _fingerprint_skip_unchanged(
            rows, doc, model_id, stored_fps, result_fps, clear_requested, index_metadata
        ):
            stats.episodes_skipped_unchanged += 1
            continue
        _mark_reindexed(doc, reindexed_episode_ids, clear_requested)
        # RFC-118 (observational): the backbone delta called this episode's derivation inputs
        # unchanged, yet the index-level fingerprint decided to re-embed. Count the drift —
        # the two definitions differ legitimately only when the embedding model changed,
        # which the backbone deliberately doesn't track.
        if backbone_changed_relpaths is not None and meta_rel not in backbone_changed_relpaths:
            stats.backbone_disagreements += 1
            logger.debug(
                "backbone delta said unchanged but index fingerprint re-embeds: %s", meta_rel
            )
        # Collect this episode's docs first, then link insights to the segment that
        # contains their grounding quote, then upsert — so linked_insight_ids /
        # source_segment_id are populated (the compound-result path needs them).
        grounding_text, grounding = _stage_hooks.insight_grounding(episode_root, meta_path, doc)
        seg_docs, ins_docs, aux_docs, linked = _episode_documents(
            rows, _vector, grounding_text, grounding, index_metadata
        )
        stats.linked += linked
        # Counts reflect rows buffered (all get flushed below).
        writer.add("segment", seg_docs)
        stats.segments += len(seg_docs)
        writer.add("insight", ins_docs)
        stats.insights += len(ins_docs)
        writer.add("aux", aux_docs)
        stats.aux += len(aux_docs)
        stats.stale_rows_pruned += checkpointer.tick(stats.episodes)

    storyline_added, storyline_ids = _append_storyline_rows(
        out,
        writer.buffers["aux"],
        index_metadata,
        model_id,
        allow_download=allow_download,
        stored_fps=stored_fps,
        result_fps=result_fps,
        clear_requested=clear_requested,
    )
    stats.aux += storyline_added

    # Final flush of any partial buffers.
    writer.flush_all()

    backend = writer.backend
    stats.stale_rows_pruned += _prune_superseded_rows(
        backend, emitted_ids, reindexed_episode_ids, clear_requested
    )
    stats.stale_rows_pruned += _prune_orphaned_storylines(backend, storyline_ids, clear_requested)
    if backend is None and not clear_requested and withheld_ids - served_ids:
        # A build whose only change is a withdrawal flushed nothing, so no backend is open; without
        # one the withheld episode's rows stayed searchable while the catalog hid it (#2677).
        backend = writer.open_existing()
    stats.stale_rows_pruned += _prune_withheld(backend, served_ids, withheld_ids, clear_requested)

    _finalize_index_build(
        backend,
        lance_path,
        clear_requested=clear_requested,
        pre_existing_tiers=pre_existing_tiers,
        overwritten_tiers=writer.overwritten_tiers,
        index_metadata=index_metadata,
        model_id=model_id,
    )
    from podcast_scraper.search.news_index import news_rows, news_topic_rows

    _build_news_rows(
        backend, lance_path, news_rows(out), news_topic_rows(out), model_id, allow_download
    )
    # D8: persist fingerprints on success so the NEXT incremental build can skip unchanged episodes.
    # A mid-build failure returns/raises before here, leaving the old sidecar → next build re-embeds
    # (safe). Skipped on a limited walk (a partial episode set would drop fingerprints for un-walked
    # episodes, forcing needless re-embeds — but never staleness).
    if limit_episodes is None:
        _write_episode_fingerprints(lance_path, result_fps)
    return stats


def _build_news_rows(
    backend: Optional[LanceDBBackend],
    lance_path: str | Path,
    news: List[Dict[str, Any]],
    topics: List[Dict[str, Any]],
    model_id: str,
    allow_download: bool,
    engine: Any = None,
) -> None:
    """News rows (RFC-134 §9): their own table, rebuilt whole, outside the podcast tiers, from
    ``news`` and ``topics`` (``news_index.news_rows`` and ``news_topic_rows``, or both from the
    corpus rows). A news-only corpus (no podcast index) gets the index directory and its model
    metadata here, so its news is searchable; a corpus with neither still creates no index. With
    ``engine`` (the rows build), a row whose text is unchanged keeps its stored vector."""
    from podcast_scraper.search.news_index import build_news_aux_table, build_news_table

    if backend is None:
        if not news and not topics:
            return
        Path(lance_path).mkdir(parents=True, exist_ok=True)
        LanceDBBackend(str(lance_path)).write_index_meta(model_id)
    n_news = build_news_table(
        Path(lance_path), news, model_id, allow_download=allow_download, engine=engine
    )
    n_topics = build_news_aux_table(
        Path(lance_path), topics, model_id, allow_download=allow_download, engine=engine
    )
    if n_news or n_topics:
        logger.info("news: %d paragraph rows, %d topic rows indexed", n_news, n_topics)


_INTEREST_FIELDS = ("doc_type", "source_id", "source_metadata_relative_path")


class IndexMetadataSink:
    """The ``doc_id -> meta`` sidecar, written to a temp file entry by entry as a build walks,
    holding only what :func:`build_interest_index` reads (``kg_entries``).

    Held as a dict, every walked item's metadata, skipped items too, was 250-350 MiB of Python on
    ing39 through the whole walk (batch 5 row 48). The temp file is one the OS names in the
    sidecar's directory; :meth:`finish` closes it, and :func:`_finalize_index_build` moves it into
    place. :meth:`discard` drops it and leaves the sidecar there as it was. A doc_id written twice
    is in the file twice, and ``json.load`` keeps the last, as the dict did. A build that died
    mid-walk left its temp file; the next sink removes it."""

    def __init__(self, sidecar_path: Path) -> None:
        self.sidecar_path = Path(sidecar_path)
        self._prefix = f".{self.sidecar_path.name}."
        for stale in self.sidecar_path.parent.glob(f"{self._prefix}*.tmp"):
            stale.unlink(missing_ok=True)
        self._file: Optional[Any] = None
        self._count = 0
        self.kg_entries: Dict[str, Dict[str, Any]] = {}

    def _opened(self) -> Any:
        if self._file is None:
            self.sidecar_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.sidecar_path.parent,
                prefix=self._prefix,
                suffix=".tmp",
                delete=False,
            )
            self._file.write("{")
        return self._file

    def __setitem__(self, doc_id: str, meta: Dict[str, Any]) -> None:
        out = self._opened()
        out.write(",\n" if self._count else "\n")
        out.write(json.dumps(doc_id, ensure_ascii=False))
        out.write(": ")
        out.write(json.dumps(meta, ensure_ascii=False, sort_keys=True))
        self._count += 1
        if meta.get("doc_type") in KG_DOC_TYPES:
            self.kg_entries[doc_id] = {k: meta[k] for k in _INTEREST_FIELDS if k in meta}

    def __len__(self) -> int:
        return self._count

    def finish(self) -> Path:
        """Close the object and the file; the path of the finished temp file."""
        out = self._opened()
        out.write("\n}")
        out.close()
        self._file = None
        return Path(out.name)

    def discard(self) -> None:
        """Close and remove the temp file; the sidecar on disk is left as it was."""
        if self._file is not None:
            self._file.close()
            Path(self._file.name).unlink(missing_ok=True)
            self._file = None


def _finalize_index_build(
    backend: Optional[LanceDBBackend],
    lance_path: str | Path,
    *,
    clear_requested: bool,
    pre_existing_tiers: set,
    overwritten_tiers: set,
    index_metadata: "Dict[str, dict] | IndexMetadataSink",
    model_id: str,
) -> None:
    """Post-walk finalize: clear stale tiers, write index meta, compact, re-emit the sidecar, and
    bump the index dir mtime (D2). Extracted from ``build_two_tier_index`` to keep it under the
    complexity gate."""
    # Full/stale reindex: MVCC-empty any tier that existed before but got no rows this build, so its
    # stale rows don't survive the "clear" (rmtree parity, no reader stranded).
    if clear_requested:
        _finalize_reindex_clear(Path(lance_path), backend, pre_existing_tiers, overwritten_tiers)
    if backend is None:
        # Nothing was written to the index, so the sidecar from the build that last changed it
        # stays; a streamed one is dropped.
        if isinstance(index_metadata, IndexMetadataSink):
            index_metadata.discard()
        return
    backend.write_index_meta(model_id)  # query path must embed in the same space
    # Reclaim the fragments + superseded versions this build created, so the index stays bounded
    # across full AND incremental reindexes; it also folds the build's new rows into the existing
    # indices. Then only a missing index is created, or every one a full reindex replaced (batch 5
    # row 39: rebuilding them all every night cost +1,552 MiB native and killed the nightly). An
    # incremental build compacts only a table that is due (row 48: +359 to +457 MiB every night
    # with changes); a full reindex compacts every table.
    backend.compact(only_if_due=not clear_requested)
    backend.create_indices(
        rebuild=(
            frozenset((*LanceDBBackend.DENSE_TIERS, *LanceDBBackend.KEYWORD_ONLY_TIERS))
            if clear_requested
            else frozenset()
        )
    )
    # Re-emit the FAISS-era ``metadata.json`` sidecar (doc_id -> meta) next to the index; the GIL
    # chunk-offset verifier reads char_start/char_end from it. Streamed: as one str it was 606 M
    # chars and held 2.3 GB on g66, plus its UTF-8 copy (database's review R13). The rows build
    # streams it as it walks (IndexMetadataSink) and only renames it into place here.
    if isinstance(index_metadata, IndexMetadataSink):
        os.replace(index_metadata.finish(), index_metadata.sidecar_path)
        interest_source: Mapping[str, Any] = index_metadata.kg_entries
    else:
        with (Path(lance_path).parent / "metadata.json").open("w", encoding="utf-8") as sidecar:
            json.dump(index_metadata, sidecar, ensure_ascii=False, sort_keys=True)
        interest_source = index_metadata
    # The serving path's interest index, so no request ever parses metadata.json (500 MB on prod).
    write_interest_index(Path(lance_path).parent, build_interest_index(interest_source))
    # D2: LanceDB upserts write into per-table SUBDIRS and don't bump the top-level index dir
    # mtime — but read_lance_index_stats() caches on that mtime (perf_cache.lance_mtime) and derives
    # last_updated from it. Bump it after any build that changed the index so the stats endpoint +
    # viewer index card refresh — INCLUDING a pipeline-subprocess reindex (an in-process cache clear
    # can't cross that boundary; the on-disk mtime can).
    try:
        os.utime(lance_path, None)
    except OSError:  # non-fatal: a stale stats card must never fail the index build
        pass
