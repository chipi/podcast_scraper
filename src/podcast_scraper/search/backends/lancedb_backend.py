"""LanceDB two-tier ``SearchBackend`` implementation (RFC-090 §3.7).

Two tables — ``segments`` (Tier 1) and ``insights`` (Tier 2) — each with a
full-text (BM25) index on ``text`` and a vector index on ``embedding``. BM25 and
vector retrieval are exposed separately so the retrieval layer (#856) fuses them
via RRF. ``lancedb`` is imported lazily so importing this module is cheap and only
instantiating the backend requires the dependency.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import re
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TYPE_CHECKING,
)

logger = logging.getLogger(__name__)

from ...languages import primary_language
from ...utils.path_validation import (
    normpath_if_under_root,
    safe_relpath_under_corpus_root,
    safe_resolve_directory,
)
from ..backend import (
    AuxDocument,
    InsightDocument,
    ScoredResult,
    SearchQuery,
    SEGMENT_FIELDS,
    SEGMENT_NONEN_FIELDS,
    SegmentDocument,
    Tier,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pyarrow as pa

# all-MiniLM-L6-v2 dimensionality.
DEFAULT_EMBED_DIM = 384

# Bump whenever the stored table schema changes so existing indexes self-heal:
# read paths report no_index on a stale index and (re)index moments rebuild it.
#   1 — initial two-tier schema (#855)
#   2 — added fields: ``publish_date`` (date/``since`` filter) on all tiers +
#       ``source_id`` (canonical graph node id → "Show on graph") on insight/aux
#   3 — added ``insight_type`` (GIL v1.1) on the insight tier so the
#       Search v3 §S8 compare ``insight_types`` filter can scope by type.
#       Corpora indexed at v2 report stale → operator reindexes to populate it.
LANCE_SCHEMA_VERSION = 3

_SEGMENT_TABLE = "segments"
_INSIGHT_TABLE = "insights"
_AUX_TABLE = "aux"

#: Non-English transcript chunks (D-14 option B / S2.9). A SEPARATE TABLE WITH NO EMBEDDING
#: COLUMN, which is the whole point: a row with no vector CANNOT appear in a semantic result,
#: whereas a language tag plus a filter is a guarantee only for as long as every query path
#: remembers the filter. There are several query paths and they are not all in one file.
#:
#: It also leaves the three existing schemas untouched, so `LANCE_SCHEMA_VERSION` does NOT move
#: and no corpus is forced to rebuild — the claim D-14 asked to be confirmed in this slice, and
#: the reason the table is added rather than a column.
_SEGMENT_NONEN_TABLE = "segments_nonen"

# How long compaction keeps superseded versions before reclaiming their files. This is a READER
# grace window: a concurrent process (the api) may be mid-read on a version the moment compaction
# supersedes it, and deleting that version's fragments out from under the in-flight read strands it
# with a "fragment not found" (and, under the retired cached-handle path, segfaulted the api). It
# must comfortably exceed the longest single search (sub-second to a few seconds); 10 minutes is
# ~100x that with margin for a loaded host, while still bounding on-disk size (the next compaction
# reclaims anything now older than the window). LanceDB's own default is 7 days for this reason —
# our earlier ``timedelta(0)`` opted out of that safety for disk and stranded concurrent readers.
_COMPACT_RETENTION = timedelta(minutes=10)

# When an incremental build's compact is due for a table (``compact(only_if_due=True)``, batch 5
# row 48): any one of these passed. Compacting every table on every night with changes cost +359
# to +457 MiB native on ing39 (179 changed items); what it does can wait, since an unindexed row is
# still found by a flat scan, only more slowly. These values are chosen, not measured: a nightly
# merge writes a few fragments a table, so compaction comes every few weeks of quiet nights.
_COMPACT_SMALL_FRAGMENTS = 100
_COMPACT_UNINDEXED_SHARE = 0.05
_COMPACT_DELETED_SHARE = 0.05

#: The index meta's ``{tier: rows}``: how many rows each tier's vector index was trained on.
VECTOR_TRAINED_ROWS = "vector_trained_rows"
#: A vector index serving this many times the rows it was trained on is reported for a retrain.
_RETRAIN_GROWTH = 2


def _segment_field_type(name: str, dim: int) -> "pa.DataType":
    """The storage type for one declared segment field.

    The NAMES are ours (``backend.SEGMENT_FIELDS``); the TYPES are pyarrow's. Keeping the mapping
    here and the list there is the whole point of the split: a unit test can assert which fields
    exist without importing pyarrow, and exactly one integration test has to confirm this adapter
    renders the declaration faithfully.
    """
    import pyarrow as pa

    if name == "embedding":
        return pa.list_(pa.float32(), dim)
    if name in ("start_time", "end_time"):
        return pa.float64()
    if name == "linked_insight_ids":
        return pa.list_(pa.string())
    return pa.string()


def _segment_schema(dim: int) -> "pa.Schema":
    """The English ``segments`` schema, DERIVED from ``backend.SEGMENT_FIELDS``."""
    import pyarrow as pa

    return pa.schema([(name, _segment_field_type(name, dim)) for name in SEGMENT_FIELDS])


def _segment_nonen_schema() -> "pa.Schema":
    """The non-English segment tier: the English segment schema MINUS ``embedding``, PLUS
    ``language``.

    Takes no ``dim`` argument, and that absence is the design. There is nowhere to put a vector,
    so no code path — present or future — can accidentally include these rows in a dense
    search. A zero vector would have been worse than useless: it would have out-ranked most
    real results.
    """
    import pyarrow as pa

    assert "embedding" not in SEGMENT_NONEN_FIELDS, (
        "SEGMENT_NONEN_FIELDS gained an embedding field — the tier's entire guarantee is that "
        "there is nowhere to put a vector"
    )
    # `dim` is unreachable here: the declaration contains no `embedding`, so the only branch of
    # `_segment_field_type` that needs it is never taken. Passing 0 states that rather than
    # inventing a dimension.
    return pa.schema([(name, _segment_field_type(name, 0)) for name in SEGMENT_NONEN_FIELDS])


def _insight_schema(dim: int) -> "pa.Schema":
    import pyarrow as pa

    return pa.schema(
        [
            ("id", pa.string()),
            ("text", pa.string()),
            ("embedding", pa.list_(pa.float32(), dim)),
            ("show_id", pa.string()),
            ("episode_id", pa.string()),
            ("speaker_id", pa.string()),
            ("entity_type", pa.string()),
            ("confidence", pa.float64()),
            ("derived", pa.bool_()),
            ("source_segment_id", pa.string()),
            ("source_tier", pa.string()),
            ("publish_date", pa.string()),
            ("source_id", pa.string()),
            ("insight_type", pa.string()),  # GIL v1.1 (Search v3 §S8 compare filter)
        ]
    )


def _aux_schema(dim: int) -> "pa.Schema":
    import pyarrow as pa

    return pa.schema(
        [
            ("id", pa.string()),
            ("text", pa.string()),
            ("embedding", pa.list_(pa.float32(), dim)),
            ("show_id", pa.string()),
            ("episode_id", pa.string()),
            ("doc_type", pa.string()),  # kg_entity | kg_topic | quote | summary
            ("source_tier", pa.string()),
            ("publish_date", pa.string()),
            ("source_id", pa.string()),
        ]
    )


#: Build no vector ANN index at all, so every vector query is an exact brute-force search. For the
#: synthetic fixture corpora only: LanceDB's IVF training takes no seed, so two builds from the
#: same rows can order near-ties differently, and the tier-3 search tests then pass or fail by
#: build (measured 2026-10-31: identical rows, different ``_indices``; main's code failed on one
#: build 2/2, passed on another). Production keeps the ANN index above ``_MIN_VECTOR_INDEX_ROWS``.
EXACT_VECTORS_ENV = "PODCAST_SEARCH_EXACT_VECTORS"


def _exact_vectors() -> bool:
    return os.environ.get(EXACT_VECTORS_ENV, "").strip().lower() in {"1", "true", "yes"}


VECTOR_CONCURRENCY_ENV = "PODCAST_SEARCH_VECTOR_CONCURRENCY"
#: Off by default: prod's tables are indexed (2026-11-08, 0 unindexed rows), and the cap only
#: earns its queueing when a large table loses its index.
_DEFAULT_VECTOR_CONCURRENCY = 0
_vector_slots: Optional[threading.BoundedSemaphore] = None
_vector_slots_size: Optional[int] = None
_vector_slots_lock = threading.Lock()
_VECTOR_WAIT: Dict[str, Any] = {}


def _vector_concurrency() -> int:
    raw = os.environ.get(VECTOR_CONCURRENCY_ENV, "").strip()
    try:
        return int(raw) if raw else _DEFAULT_VECTOR_CONCURRENCY
    except ValueError:
        return _DEFAULT_VECTOR_CONCURRENCY


def _observe_vector_wait(seconds: float) -> None:
    """``podcast_search_vector_wait_seconds``: what the cap costs a query. Never raises."""
    try:
        if "h" not in _VECTOR_WAIT:
            from prometheus_client import Histogram

            _VECTOR_WAIT["h"] = Histogram(
                "podcast_search_vector_wait_seconds",
                "Seconds a vector search waited for a slot (PODCAST_SEARCH_VECTOR_CONCURRENCY).",
                buckets=(0.005, 0.025, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
            )
        _VECTOR_WAIT["h"].observe(seconds)
    except Exception:  # noqa: BLE001 - telemetry never breaks a search (ADR-120)
        pass


@contextlib.contextmanager
def _vector_slot() -> "Iterator[None]":
    """Hold one of the process's vector-search slots for the duration of a search.

    A vector query over rows no ANN index covers scans their embeddings whole, and that scan's
    memory grows with the rows: on a local 2.25 M-row x 384 table one query took +1.8 GB, four at
    once +4.8 to +5.9 GB; with the IVF index, +62 to +127 MB (2026-11-08). A cap of N keeps the
    worst case at N scans at once. ``0`` or less (the default): no cap.
    """
    global _vector_slots, _vector_slots_size
    size = _vector_concurrency()
    if size <= 0:
        yield
        return
    with _vector_slots_lock:
        if _vector_slots is None or _vector_slots_size != size:
            _vector_slots, _vector_slots_size = threading.BoundedSemaphore(size), size
        slots = _vector_slots
    started = time.monotonic()
    slots.acquire()
    _observe_vector_wait(time.monotonic() - started)
    try:
        yield
    finally:
        slots.release()


def _index_kinds(table: Any) -> set:
    """``{"fts", "vector"}``, or the part of it the table has. Unreadable: none, so the caller
    creates both, as every build did before."""
    try:
        return {
            "fts" if "fts" in str(idx.index_type).lower() else "vector"
            for idx in table.list_indices()
        }
    except Exception:  # noqa: BLE001 - an unreadable list means build them, not fail the build
        return set()


def _report_growth(tier: str, n_rows: int, trained: Dict[str, int]) -> None:
    """Say when a vector index serves ``_RETRAIN_GROWTH`` times the rows it was trained on. An
    index with no count on record (built before the count was kept) takes ``n_rows`` as its own."""
    if tier not in trained:
        trained[tier] = n_rows
        return
    if n_rows >= _RETRAIN_GROWTH * trained[tier]:
        logger.warning(
            "LanceDB vector index for the %s table was trained on %d rows and now serves %d: "
            "retrain it with a one-off `index --retrain-indices` (the build does not, it would "
            "cost what a full index rebuild does)",
            tier,
            trained[tier],
            n_rows,
        )


class LanceDBBackend:
    """Embedded LanceDB backend (segments + insights + aux), BM25 + vector per tier."""

    TABLES = {
        "segment": _SEGMENT_TABLE,
        "insight": _INSIGHT_TABLE,
        "aux": _AUX_TABLE,
        "segment_nonen": _SEGMENT_NONEN_TABLE,
    }

    #: Tiers that carry vectors. `segment_nonen` is deliberately absent, so every dense path
    #: derives its tier list from here rather than from ``TABLES``.
    DENSE_TIERS = ("segment", "insight", "aux")

    #: Tiers consulted for the KEYWORD leg only.
    KEYWORD_ONLY_TIERS = ("segment_nonen",)

    # Minimum rows before building the IVF vector ANN index. Below this the native
    # index build can SIGSEGV (too few rows to train IVF centroids) and LanceDB
    # falls back to brute-force search anyway — so skip it (review / segfault fix).
    _MIN_VECTOR_INDEX_ROWS = 256

    INDEX_META_FILE = "index_meta.json"

    def __init__(self, path: str, *, embed_dim: int = DEFAULT_EMBED_DIM) -> None:
        import lancedb

        self.path = path
        # One long-lived connection, reused by every request/thread (the api holds this backend for
        # the process lifetime). Table HANDLES are NOT cached: every read/write opens the table
        # fresh via ``self.db.open_table`` so it sees the latest committed version — LanceDB's
        # documented server pattern. A cached handle keeps pointing at old fragments that another
        # process's ``optimize()``/``compact()`` then deletes, which is both the stale-"not found"
        # bug and (when a handle is swapped under concurrent readers) a native use-after-free crash.
        self.db = lancedb.connect(path)
        self.embed_dim = embed_dim

    # --- index metadata sidecar ------------------------------------------------

    # Each FS sink below resolves the sidecar inline via the recognized sanitizer chain
    # (mirrors the proven jobs_log_path idiom): safe_resolve_directory →
    # safe_relpath_under_corpus_root → normpath_if_under_root, then an inline
    # ``# codeql[...]`` pragma at the sink (docs/ci/CODEQL_DISMISSALS.md Type 1; the
    # corpus path is sanitized cross-function at the route, which CodeQL cannot model).

    def write_index_meta(
        self, embedding_model: str, *, document: Optional[Dict[str, Any]] = None
    ) -> None:
        """Record the embedding model + dim alongside the index (queries must match), keeping
        the rows each vector index was trained on. ``document``: the whole meta as read and
        updated by ``create_indices``, written as it is (its model, dim and schema version are
        the build's, not this backend's)."""
        import json
        import os

        meta: Dict[str, Any]
        if document is not None:
            meta = document
        else:
            meta = {
                "embedding_model": embedding_model,
                "embed_dim": self.embed_dim,
                "schema_version": LANCE_SCHEMA_VERSION,
            }
            trained = (self.read_index_meta() or {}).get(VECTOR_TRAINED_ROWS)
            if isinstance(trained, dict):
                meta[VECTOR_TRAINED_ROWS] = trained
        root_res = safe_resolve_directory(Path(self.path))
        if root_res is None:
            return
        root_s = os.path.normpath(str(root_res))
        verified = safe_relpath_under_corpus_root(root_res, self.INDEX_META_FILE)
        if not verified:
            return
        meta_path = normpath_if_under_root(os.path.normpath(verified), root_s)
        if not meta_path:
            return
        # codeql[py/path-injection] -- meta_path via normpath_if_under_root (Type 1).
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh)

    def read_index_meta(self) -> Optional[Dict[str, Any]]:
        """Return ``{embedding_model, embed_dim}`` written at build time, or ``None``."""
        import json
        import os

        root_res = safe_resolve_directory(Path(self.path))
        if root_res is None:
            return None
        root_s = os.path.normpath(str(root_res))
        verified = safe_relpath_under_corpus_root(root_res, self.INDEX_META_FILE)
        if not verified:
            return None
        meta_path = normpath_if_under_root(os.path.normpath(verified), root_s)
        if not meta_path:
            return None
        # codeql[py/path-injection] -- meta_path via normpath_if_under_root (Type 1).
        if not os.path.isfile(meta_path):
            return None
        try:
            # codeql[py/path-injection] -- meta_path via normpath_if_under_root (Type 1).
            with open(meta_path, encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    # --- table lifecycle -------------------------------------------------------

    def _open_if_exists(self, tier: str):
        """Open the tier's table FRESH against the current version, or None if it doesn't exist.

        Never cached: a reused handle would keep pointing at fragments a concurrent ``optimize()``
        later prunes. Opening fresh is LanceDB's documented per-request pattern and is what makes
        reads correct under a compacting writer and safe under concurrent readers (each caller gets
        its own handle — nothing shared is mutated on the read path).
        """
        try:
            return self.db.open_table(self.TABLES[tier])
        except Exception:  # noqa: BLE001 - table does not exist yet
            return None

    def _fresh_read(
        self, tier: str, run: "Callable[[Any], List[Dict[str, Any]]]"
    ) -> "Optional[List[Dict[str, Any]]]":
        """Open the tier FRESH (LanceDB's documented server pattern — no cached table handle) and
        run ``run(table) -> rows``, or None if the tier has no table. Concurrent reads need no
        serialization: the #1205 crash was LanceDB's native hybrid combine, now removed at the
        retrieval layer (single-modality FTS/vector + Python-side RRF)."""
        table = self._open_if_exists(tier)
        if table is None:
            return None
        return run(table)

    _SCHEMAS = {"segment": _segment_schema, "insight": _insight_schema, "aux": _aux_schema}

    #: Schemas that take no embedding dimension, because they carry no vector (S2.9).
    _VECTORLESS_SCHEMAS = {"segment_nonen": _segment_nonen_schema}

    def _ensure_table(self, tier: str):
        table = self._open_if_exists(tier)
        if table is not None:
            return table
        if tier in self._VECTORLESS_SCHEMAS:
            return self.db.create_table(self.TABLES[tier], schema=self._VECTORLESS_SCHEMAS[tier]())
        schema = self._SCHEMAS[tier](self.embed_dim)
        return self.db.create_table(self.TABLES[tier], schema=schema)

    #: Logical tier -> every PHYSICAL table a single write to it replaces.
    #:
    #: `replace_segments`/`upsert_segments` take one batch and split it across `segments` and
    #: `segments_nonen`, so a caller that records "I overwrote `segment`" has in fact overwritten
    #: both. Keeping that fact here, beside the splitter, is what stops the two from drifting:
    #: a reindex's stale-tier sweep subtracted the logical name only, so `segment_nonen` read as
    #: never-written and was emptied immediately after its rows were written.
    _TIERS_WRITTEN_TOGETHER: Dict[str, tuple] = {
        "segment": ("segment", "segment_nonen"),
    }

    @classmethod
    def physical_tiers_written_with(cls, tier: str) -> tuple:
        """Every physical tier a single write to the logical *tier* replaces (itself included)."""
        return cls._TIERS_WRITTEN_TOGETHER.get(tier, (tier,))

    def has_tier(self, tier: str) -> bool:
        """Whether this index has the tier's table at all.

        The read path needs this because `segments_nonen` is ABSENT on every index built before
        S2.9 — which is all of them — and a missing table must read as "no non-English content"
        rather than as an error. That tolerance is what lets the table be added without forcing
        a rebuild (D-14).
        """
        return self._open_if_exists(tier) is not None

    def create_indices(self, rebuild: AbstractSet[str] = frozenset()) -> None:
        """Create the FTS (required for BM25) and vector indices a table is missing, and every
        index of a tier in ``rebuild``.

        An index that exists is left alone: ``compact`` (``optimize``) folds new rows into it, and
        rows no index covers yet are searched by a scan. Rebuilding every index on every build
        took +1,552 MiB native in 10 s on ing39 with nothing re-indexed (batch 5 row 39), which
        killed the nightly under its cap. ``rebuild`` is for what a full reindex replaced, and for
        ``index --retrain-indices``. The rows a vector index was trained on go into the index meta
        (when there is one); once a tier holds ``_RETRAIN_GROWTH`` times as many, this says so and
        still trains nothing, since a retrain costs what the rebuild did.

        The vector ANN (IVF) index is built only above ``_MIN_VECTOR_INDEX_ROWS``:
        training an IVF index on too few rows can **SIGSEGV** in the native lance
        layer — an uncatchable crash that the ``try/except`` below cannot stop (it
        segfaulted the ``cloud_balanced_single`` acceptance arm, leaving an
        ``empty_vector_index``). Below the threshold, LanceDB uses brute-force
        search anyway, so the ANN index is unnecessary. An empty table is skipped
        entirely.
        """
        meta = self.read_index_meta()
        trained: Dict[str, int] = dict((meta or {}).get(VECTOR_TRAINED_ROWS) or {})
        recorded = dict(trained)
        # The non-English tier is included for FTS and EXCLUDED from the vector index below —
        # it has no `embedding` column to index, which is the point of the separate table (S2.9).
        for tier in (*self.DENSE_TIERS, *self.KEYWORD_ONLY_TIERS):
            table = self._open_if_exists(tier)
            if table is None:
                continue  # tier never populated (e.g. a corpus with no kg/quote rows)
            try:
                n_rows = int(table.count_rows())
            except Exception:  # noqa: BLE001 - defensive: treat unknown as empty
                n_rows = 0
            if n_rows <= 0:
                continue  # nothing to index; a native build on 0 rows can SIGSEGV
            again = tier in rebuild
            present = _index_kinds(table)
            if again or "fts" not in present:
                table.create_fts_index("text", replace=True)
            if tier in self.KEYWORD_ONLY_TIERS:
                continue  # no vector column: BM25 is the only retrieval this tier supports
            if n_rows < self._MIN_VECTOR_INDEX_ROWS or _exact_vectors():
                continue  # brute-force search below the ANN training floor, or when asked for
            if not again and "vector" in present:
                _report_growth(tier, n_rows, trained)
                continue
            try:
                table.create_index(vector_column_name="embedding", replace=True)
                trained[tier] = n_rows
            except Exception as exc:  # noqa: BLE001 - the build must not fail on it, but say so
                # Above the floor a missing ANN index is not harmless: every vector query then
                # scans the whole embedding column, slower and with memory growing with the rows
                # (+1.8 GB per query on a local 2.25 M-row table, 2026-11-08).
                logger.warning(
                    "LanceDB vector index NOT built for the %s table (%d rows): every vector "
                    "query on it is a full scan until the next build succeeds: %s",
                    tier,
                    n_rows,
                    exc,
                )
        if meta is not None and trained != recorded:
            self.write_index_meta(
                str(meta.get("embedding_model") or ""),
                document={**meta, VECTOR_TRAINED_ROWS: trained},
            )

    def index_coverage(self) -> List[Dict[str, Any]]:
        """Per table: its rows, and for each index kind (``vector``, ``fts``) whether it exists and
        how many rows it does not cover yet. Read-only.

        Rows a vector index does not cover are searched by a full scan of their embeddings, and a
        dense table above the ANN floor with no vector index is scanned whole on every vector
        query. Unreadable tables are left out.
        """
        out: List[Dict[str, Any]] = []
        for tier in (*self.DENSE_TIERS, *self.KEYWORD_ONLY_TIERS):
            table = self._open_if_exists(tier)
            if table is None:
                continue
            try:
                rows = int(table.count_rows())
                found: Dict[str, Optional[int]] = {"vector": None, "fts": None}
                for idx in table.list_indices():
                    kind = "fts" if "fts" in str(idx.index_type).lower() else "vector"
                    stats = table.index_stats(idx.name)
                    found[kind] = int(getattr(stats, "num_unindexed_rows", 0) or 0)
            except Exception as exc:  # noqa: BLE001 - coverage is advisory; skip the table
                logger.debug("index coverage skipped for %s: %s", tier, exc)
                continue
            for kind, unindexed in found.items():
                if kind == "vector" and tier in self.KEYWORD_ONLY_TIERS:
                    continue  # no embedding column: a vector index is not expected
                out.append(
                    {
                        "table": self.TABLES[tier],
                        "index": kind,
                        "rows": rows,
                        "present": unindexed is not None,
                        "unindexed_rows": rows if unindexed is None else unindexed,
                    }
                )
        return out

    def compact(self, *, only_if_due: bool = False) -> None:
        """Compact data fragments + prune old versions on every table.

        LanceDB is MVCC and the indexer upserts **one document at a time**, so each
        build (and every incremental post-pipeline reindex) appends thousands of tiny
        fragments + versions that are never reclaimed — the index grows unbounded
        (observed: a single ``aux`` table at 8k fragments / 2.7G). ``optimize`` merges
        the fragments (the main disk win) and prunes versions older than
        ``_COMPACT_RETENTION``, which keeps that grace window for any in-flight reader
        on the just-superseded version (see the constant). Best-effort: a compaction
        failure must never fail the build.

        ``only_if_due`` (an incremental build) compacts only the tables :meth:`_compact_due` says
        are due, and logs the numbers for the others.
        """
        for tier in (*self.DENSE_TIERS, *self.KEYWORD_ONLY_TIERS):
            table = self._open_if_exists(tier)
            if table is None:
                continue
            if only_if_due:
                due, why = self._compact_due(table)
                if not due:
                    logger.info("LanceDB compaction not due for %s table: %s", tier, why)
                    continue
            try:
                table.optimize(cleanup_older_than=_COMPACT_RETENTION)
            except Exception as exc:  # noqa: BLE001 - optimize is best-effort
                logger.warning("LanceDB compaction skipped for %s table: %s", tier, exc)

    @staticmethod
    def _compact_due(table: Any) -> Tuple[bool, str]:
        """Whether a table passes a compaction threshold, and the numbers; due when its stats
        cannot be read, so an unreadable table is never left to grow."""
        try:
            stats = table.stats()
            rows = max(1, int(stats.get("num_rows") or 0))
            small = int((stats.get("fragment_stats") or {}).get("num_small_fragments") or 0)
            deleted = int(stats.get("num_deleted_rows") or 0)
            unindexed = max(
                (
                    int(table.index_stats(i.name).num_unindexed_rows or 0)
                    for i in table.list_indices()
                ),
                default=0,
            )
        except Exception as exc:  # noqa: BLE001 - unknown is due
            return True, f"stats unreadable ({exc})"
        why = (
            f"{small} small fragment(s), {unindexed} unindexed and {deleted} deleted row(s) "
            f"of {rows}"
        )
        due = (
            small >= _COMPACT_SMALL_FRAGMENTS
            or unindexed > _COMPACT_UNINDEXED_SHARE * rows
            or deleted > _COMPACT_DELETED_SHARE * rows
        )
        return due, why

    def _tables_for_tier(self, tier: Tier, *, keyword: bool = False) -> List[str]:
        """The tiers to read for this request.

        ``keyword=True`` adds the vector-less tiers (S2.9). They are consulted for BM25 ONLY —
        not because a filter excludes them from dense search, but because they have no vector
        column at all, so a dense query has nothing to match against. The separation is in the
        storage; this just declines to open a table that cannot answer the question asked.

        A SCOPED request gets its counterpart too. This used to return a bare ``[tier]`` for
        anything but ``"all"``, so `doc_types=["transcript"]` — the episode transcript search,
        whose whole job is "find this in the transcript" — could never reach `segments_nonen`,
        and a verbatim sentence from a Spanish episode's own body matched nothing. Having no
        vector column decides which SIGNAL can read a tier, not which SCOPE it belongs to;
        `segment_nonen` is a segment tier either way.
        """
        if tier == "all":
            tiers = list(self.DENSE_TIERS)
            if keyword:
                tiers.extend(self.KEYWORD_ONLY_TIERS)
            return tiers
        if keyword:
            return [
                physical
                for physical in self.physical_tiers_written_with(tier)
                if physical == tier or physical in self.KEYWORD_ONLY_TIERS
            ]
        return [tier]

    # --- retrieval -------------------------------------------------------------

    @staticmethod
    def _sql_str(v: object) -> str:
        # Escape single quotes so a value can't break out of the literal even if a
        # caller ever passes user data (review low/lancedb-sql). OQ-3 stop-gap.
        return str(v).replace("'", "''")

    #: A filter key is ``<column>`` (equals) or ``<column>__<op>``: ``in`` (a list of values),
    #: ``notin`` (none of a list, or NULL: a row naming no episode is kept), ``gte`` (string >=,
    #: e.g. an ISO date) or ``contains`` (case-insensitive substring). Column
    #: names are validated, values quoted — a key never reaches the SQL unchecked.
    _FILTER_COLUMN = re.compile(r"[a-z_][a-z0-9_]*")

    def _to_sql(self, filters: Dict) -> str | None:
        # OQ-3 (RFC-090): values are quoted (``_sql_str``) and column names validated; the
        # filters come from server code (scopes), never a raw user-typed key.
        if not filters:
            return None
        parts: List[str] = []
        for key, value in filters.items():
            column, _, op = str(key).partition("__")
            if not self._FILTER_COLUMN.fullmatch(column):
                raise ValueError(f"invalid filter column: {key!r}")
            if op == "":
                parts.append(f"{column} = '{self._sql_str(value)}'")
            elif op == "in":
                values = [f"'{self._sql_str(v)}'" for v in value]
                parts.append(f"{column} IN ({', '.join(values)})" if values else "1 = 0")
            elif op == "notin":
                values = [f"'{self._sql_str(v)}'" for v in value]
                if values:
                    parts.append(f"({column} IS NULL OR {column} NOT IN ({', '.join(values)}))")
            elif op == "gte":
                parts.append(f"{column} >= '{self._sql_str(value)}'")
            elif op == "contains":
                # LIKE wildcards in the value (`%`, `_`) only widen the match, never narrow it;
                # the exact substring check downstream (`_hit_passes_cli_filters`) still runs.
                needle = self._sql_str(str(value).lower())
                parts.append(f"lower({column}) LIKE '%{needle}%'")
            else:
                raise ValueError(f"invalid filter operator: {key!r}")
        return " AND ".join(parts) or None

    def _where_for(self, query: SearchQuery, tier: str) -> str | None:
        """The shared filters AND this tier's own scope (``SearchQuery.tier_filters``)."""
        parts = [
            p
            for p in (self._to_sql(query.filters), self._to_sql(query.tier_filters.get(tier) or {}))
            if p
        ]
        return " AND ".join(f"({p})" for p in parts) if parts else None

    def _run(self, query: SearchQuery, *, query_type: str, score_key: str) -> List[ScoredResult]:
        hits: List[tuple[float, Dict[str, Any], str]] = []
        search_target = query.text if query_type == "fts" else query.embedding
        where: str | None = None

        def _run_tier(table: Any) -> List[Dict[str, Any]]:
            req = table.search(search_target, query_type=query_type)
            if where:
                # Explicitly BEFORE ranking: a post-filter would rank the whole table, keep `k`,
                # and then drop rows outside the scope (search within one episode came back empty
                # that way). LanceDB leaves the vector default unset; keyword search defaults to it.
                req = req.where(where, prefilter=True)
            return list(req.limit(query.k).to_list())

        def _run_keyword_only_tier(table: Any) -> List[Dict[str, Any]]:
            """Same query, minus any filter naming a column this tier does not have.

            The non-English tier mirrors the English segment schema, so the shared filters
            apply — but it is a different table and a filter referencing a column it lacks
            would raise rather than return nothing. Falling back to the unfiltered query would
            LEAK rows past a filter, so the read is skipped instead.
            """
            try:
                return _run_tier(table)
            except Exception as exc:  # noqa: BLE001 — a tier that cannot answer returns nothing
                # The EXPECTED case is a filter naming a column this tier lacks; that is a
                # routine skip and stays quiet. Anything else is a real failure of this tier,
                # and `debug` hid one for exactly as long as it existed: an empty
                # `segments_nonen` gets no FTS index, so every BM25 read raised "Cannot perform
                # full text search unless an INVERTED index has been created" and the whole
                # non-English layer returned nothing, silently, on every query.
                text = str(exc).lower()
                expected = "no such column" in text or "column" in text and "not found" in text
                if expected:
                    logger.debug("keyword-only tier read skipped (filter column): %s", exc)
                else:
                    logger.warning(
                        "keyword-only tier %r could not answer the query, so NO non-English "
                        "results are included: %s",
                        tier,
                        exc,
                    )
                return []

        for tier in self._tables_for_tier(query.tier, keyword=query_type == "fts"):
            if tier in query.tier_filters and query.tier_filters[tier] is None:
                continue  # the scope can have no match in this table
            where = self._where_for(query, tier)
            runner = _run_keyword_only_tier if tier in self.KEYWORD_ONLY_TIERS else _run_tier
            rows_list = self._fresh_read(tier, runner)  # fresh open per read (#1205)
            if rows_list is None:
                continue
            for row in rows_list:
                raw = float(row.get(score_key, 0.0) or 0.0)
                # BM25 _score: higher is better; vector _distance: lower is better.
                score = raw if query_type == "fts" else 1.0 / (1.0 + raw)
                row.pop("embedding", None)  # keep payload lean
                hits.append((score, row, tier))
        # Equal scores ranked by the doc id, then the tier, never by the order the table returned
        # them in: that order varies between index builds over the same rows (2026-11-12).
        hits.sort(key=lambda h: (-h[0], str(h[1].get("id")), h[2]))
        signal = "bm25" if query_type == "fts" else "vector"
        return [
            ScoredResult(
                doc_id=str(row.get("id")),
                score=score,
                rank=i + 1,
                payload=row,
                signal=signal,
                source_tier=tier,
            )
            for i, (score, row, tier) in enumerate(hits)
        ]

    def search_bm25(self, query: SearchQuery) -> List[ScoredResult]:
        """BM25 (FTS) results over the query's tier(s) (signal ``bm25``)."""
        return self._run(query, query_type="fts", score_key="_score")

    def search_vector(self, query: SearchQuery) -> List[ScoredResult]:
        """Dense-vector results over the query's tier(s) (signal ``vector``), at most
        ``PODCAST_SEARCH_VECTOR_CONCURRENCY`` at once in this process (:func:`_vector_slot`)."""
        with _vector_slot():
            return self._run(query, query_type="vector", score_key="_distance")

    # NOTE: there is deliberately no ``search_hybrid``. LanceDB's native in-engine hybrid combine
    # (``_normalize_scores`` -> native ``pyarrow.compute``) hard-SIGSEGVs the api under the digest
    # fan-out (#1205), so ADR-099 Stage 2 was reverted: the retrieval layer fuses ``search_bm25`` +
    # ``search_vector`` with a Python-side RRF (``fusion.rrf_fuse``) instead.

    # --- writes ----------------------------------------------------------------

    def _upsert_many(self, tier: str, rows: List[Dict[str, Any]]) -> None:
        """Upsert a batch of rows in a SINGLE merge_insert transaction.

        One transaction per batch (not per row) is what keeps the index from
        fragmenting: LanceDB writes one data file + one version per ``execute``, so
        batching N rows is N× fewer fragments/versions than per-document upserts.
        """
        if not rows:
            return
        table = self._ensure_table(tier)
        (
            table.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(rows)
        )

    def _upsert(self, tier: str, data: Dict[str, Any]) -> None:
        self._upsert_many(tier, [data])

    def upsert_segment(self, doc: SegmentDocument) -> None:
        """Insert or update a Tier-1 segment document.

        Routes through the SAME splitter the batch path uses. Writing
        ``dataclasses.asdict(doc)`` straight to the `segment` tier was a real failure: the
        English schema has no `language` column, so every caller of this method broke the
        moment the field was added. One router, both paths.
        """
        english, non_english = self._split_segments_by_language([doc])
        if english:
            self._upsert("segment", english[0])
        if non_english:
            self._upsert("segment_nonen", non_english[0])

    def upsert_insight(self, doc: InsightDocument) -> None:
        """Insert or update a Tier-2 insight document."""
        self._upsert("insight", dataclasses.asdict(doc))

    def upsert_aux(self, doc: AuxDocument) -> None:
        """Insert or update an aux document (kg_entity / kg_topic / quote / summary)."""
        self._upsert("aux", dataclasses.asdict(doc))

    @staticmethod
    def _split_segments_by_language(
        docs: List[SegmentDocument],
    ) -> "tuple[List[Dict[str, Any]], List[Dict[str, Any]]]":
        """``(english_rows, non_english_rows)`` — the router, in one place (S2.9).

        English rows keep the `segments` schema exactly (no `language` field, so the stored
        schema does not move). Non-English rows drop `embedding` and gain `language`: there is
        no column to hold a vector, which is what makes "cannot appear in a semantic result" a
        property of the storage rather than of every query path remembering a filter.

        A row with no language routes ENGLISH, because most of the corpus predates language
        resolution and sending those to a keyword-only tier would silently remove them from
        semantic search — a large, invisible regression for the corpus that works today.
        """
        english: List[Dict[str, Any]] = []
        non_english: List[Dict[str, Any]] = []
        for doc in docs:
            row = dataclasses.asdict(doc)
            language = (row.pop("language", None) or "").strip().lower()
            if not language or primary_language(language) == "en":
                english.append(row)
                continue
            row.pop("embedding", None)
            row["language"] = primary_language(language)
            non_english.append(row)
        return english, non_english

    def upsert_segments(self, docs: List[SegmentDocument]) -> None:
        """Batch-upsert Tier-1 segments in one transaction (see ``_upsert_many``).

        Routes by language: English rows to `segments`, everything else to the vector-less
        `segments_nonen` tier (S2.9 / D-14 option B).
        """
        english, non_english = self._split_segments_by_language(docs)
        if english:
            self._upsert_many("segment", english)
        if non_english:
            self._upsert_many("segment_nonen", non_english)

    def upsert_insights(self, docs: List[InsightDocument]) -> None:
        """Batch-upsert Tier-2 insights in one transaction."""
        self._upsert_many("insight", [dataclasses.asdict(d) for d in docs])

    def upsert_auxes(self, docs: List[AuxDocument]) -> None:
        """Batch-upsert aux rows in one transaction."""
        self._upsert_many("aux", [dataclasses.asdict(d) for d in docs])

    # --- MVCC full-reindex clear (#1206) ---------------------------------------

    def existing_tier_tables(self) -> List[str]:
        """Return the logical tiers (``segment``/``insight``/``aux``) whose table exists on disk.

        Probes each tier via ``_open_if_exists`` (the same existence check the read path uses)
        rather than listing table names — no dependency on the connection's table-listing API.
        """
        return [tier for tier in self.TABLES if self._open_if_exists(tier) is not None]

    def _replace_many(self, tier: str, rows: List[Dict[str, Any]]) -> None:
        """Replace a tier's table wholesale in one MVCC ``overwrite`` transaction.

        A *full* reindex must not inherit stale rows, but ``rmtree``-ing the index dir
        yanks fragment files out from under any in-flight api read -> ``Not found`` (#1206).
        ``mode="overwrite"`` instead commits a NEW version in the SAME dataset dir, so a
        reader pinned to the prior version keeps resolving its fragments within the
        ``_COMPACT_RETENTION`` grace window. Schema is sized from ``self.embed_dim`` (set
        on the first embedded doc), so a schema bump lands here too.
        """
        if not rows:
            return
        schema = self._schema_for(tier)
        self.db.create_table(self.TABLES[tier], data=rows, schema=schema, mode="overwrite")

    def _schema_for(self, tier: str) -> "pa.Schema":
        """The tier's Arrow schema — vector-less tiers take no dimension (S2.9)."""
        if tier in self._VECTORLESS_SCHEMAS:
            return self._VECTORLESS_SCHEMAS[tier]()
        return self._SCHEMAS[tier](self.embed_dim)

    def replace_segments(self, docs: List[SegmentDocument]) -> None:
        """MVCC-replace the segment tables with exactly *docs* (full-reindex first flush).

        BOTH tiers are replaced, and the non-English one is replaced even when *docs* contains
        no non-English rows. A full reindex that replaced only `segments` would leave the old
        `segments_nonen` rows serving alongside fresh English ones — stale content from a
        previous build, which is exactly what "replace" exists to prevent.
        """
        english, non_english = self._split_segments_by_language(docs)
        self._replace_many("segment", english)
        if non_english:
            self._replace_many("segment_nonen", non_english)
        elif self.has_tier("segment_nonen"):
            # `_replace_many` no-ops on an empty batch, which for a normal tier is right. Here
            # it would leave a PREVIOUS build's non-English rows serving beside fresh English
            # ones — an English-only reindex silently inheriting stale Spanish. Clear instead.
            self.clear_tier_mvcc("segment_nonen")

    def replace_insights(self, docs: List[InsightDocument]) -> None:
        """MVCC-replace the insight table with exactly *docs* (full-reindex first flush)."""
        self._replace_many("insight", [dataclasses.asdict(d) for d in docs])

    def replace_auxes(self, docs: List[AuxDocument]) -> None:
        """MVCC-replace the aux table with exactly *docs* (full-reindex first flush)."""
        self._replace_many("aux", [dataclasses.asdict(d) for d in docs])

    def clear_tier_mvcc(self, tier: str) -> None:
        """MVCC-empty an existing tier table without deleting its directory (#1206).

        Used at the end of a full reindex for any tier that existed before but received
        no rows this build (else its stale rows would survive the "clear"). Overwrites the
        table with an empty one carrying its current on-disk schema — a new version in
        place — so concurrent readers keep the old version's fragments during the grace
        window instead of hitting ``Not found``.
        """
        existing = self._open_if_exists(tier)
        if existing is None:
            return
        self.db.create_table(self.TABLES[tier], schema=existing.schema, mode="overwrite")

    def prune_rows_by_doc_type(self, tier: str, doc_type: str, keep_ids: set[str]) -> int:
        """Delete rows of *doc_type* in *tier* whose id is NOT in *keep_ids*.

        The corpus-level sibling of :meth:`prune_episode_rows`, which cannot help here: it scopes
        its predicate to one ``episode_id``, and a corpus-level row has none.

        Needed because ``thc:`` storyline ids are LABEL-DERIVED — relabel or re-anchor a theme
        cluster and it mints a new id, leaving the previous row in the index. The pipeline path is
        always incremental (nothing passes ``drop_existing``), so without this those orphans
        accumulate on every enrichment rerun and keep surfacing in search (review, 2026-09-17).

        Same ordering discipline as the per-episode prune: called AFTER this build's rows are
        written, so a crash leaves both generations rather than none. An empty ``keep_ids`` removes
        every row of the type — correct when the artifact is gone, and the caller decides that.

        Returns the number of rows removed.
        """
        table = self._open_if_exists(tier)
        if table is None:
            return 0
        dt = self._sql_str(doc_type)
        if keep_ids:
            keep = ", ".join(f"'{self._sql_str(k)}'" for k in sorted(keep_ids))
            predicate = f"doc_type = '{dt}' AND id NOT IN ({keep})"
        else:
            predicate = f"doc_type = '{dt}'"
        try:
            before = int(table.count_rows())
            table.delete(predicate)
            return max(0, before - int(table.count_rows()))
        except Exception:  # noqa: BLE001 - a prune failure must not fail the build
            logger.warning(
                "prune_rows_by_doc_type: delete failed for tier=%s doc_type=%s; "
                "orphaned rows may remain until a full reindex",
                tier,
                doc_type,
                exc_info=True,
            )
            return 0

    def count_episode_rows(self, tier: str, episode_id: str) -> int:
        """Rows currently stored for *episode_id* in *tier*, or 0 when the tier does not exist.

        Exists so the caller can compare what a build EMITTED against what is already indexed
        before deleting anything — see ``_prune_superseded_rows``. Without that comparison a
        build that read a half-written artifact prunes the healthy rows it failed to re-emit.
        """
        table = self._open_if_exists(tier)
        if table is None:
            return 0
        try:
            return int(table.count_rows(f"episode_id = '{self._sql_str(episode_id)}'"))
        except Exception:  # noqa: BLE001 - a count failure must not fail the build
            logger.warning("count_episode_rows failed for tier=%s episode_id=%s", tier, episode_id)
            return 0

    def episode_rows(self, tier: str, episode_id: str, columns: Sequence[str]) -> List[dict]:
        """``columns`` of every row of *episode_id* in *tier*; empty when the tier does not
        exist. For a caller that must know what a prune is about to remove."""
        table = self._open_if_exists(tier)
        if table is None:
            return []
        where = f"episode_id = '{self._sql_str(episode_id)}'"
        count = int(table.count_rows(where))
        if not count:
            return []
        return list(table.search().where(where).select(list(columns)).limit(count).to_list())

    def episode_ids(self, tier: str) -> set[str]:
        """Every ``episode_id`` with a row in *tier* (that column only is read); empty when the
        tier does not exist."""
        table = self._open_if_exists(tier)
        if table is None:
            return set()
        count = int(table.count_rows())
        if not count:
            return set()
        found = table.search().select(["episode_id"]).limit(count).to_arrow()
        return {str(v) for v in found.column("episode_id").to_pylist() if v}

    def prune_episode_rows(self, tier: str, episode_id: str, keep_ids: set[str]) -> int:
        """Delete rows for *episode_id* in *tier* whose id is NOT in *keep_ids* (#1969).

        Incremental indexing upserts on ``id``. Per-episode rows (episode_title, …) carry
        episode-keyed ids and are overwritten; DERIVED rows (insight / quote / kg_topic /
        kg_entity) are content-keyed, so re-indexing a reprocessed episode INSERTS the new run's
        rows beside the previous run's instead of replacing them. Nothing ever removed the old
        ones, so search served insights and quotes from runs that were no longer canonical —
        silently, because stale rows make counts larger rather than smaller.

        Ordering is deliberate: this runs AFTER the episode's new rows are written, never before.
        A crash mid-build then leaves both generations (today's behaviour, recoverable by a
        rebuild) rather than neither. A delete-then-insert would open a window where the episode
        has no rows at all.

        Returns the number of rows removed, for the build stats.
        """
        table = self._open_if_exists(tier)
        if table is None:
            return 0
        ep = self._sql_str(episode_id)
        if keep_ids:
            keep = ", ".join(f"'{self._sql_str(k)}'" for k in sorted(keep_ids))
            predicate = f"episode_id = '{ep}' AND id NOT IN ({keep})"
        else:
            # No rows emitted for this episode this build — caller guards against pruning an
            # episode it did not index, so reaching here means "remove what is left".
            predicate = f"episode_id = '{ep}'"
        try:
            before = int(table.count_rows())
            table.delete(predicate)
            return max(0, before - int(table.count_rows()))
        except Exception:  # noqa: BLE001 - a prune failure must not fail the build
            logger.warning(
                "prune_episode_rows: delete failed for tier=%s episode_id=%s; "
                "stale rows from a superseded run may remain until a full reindex",
                tier,
                episode_id,
                exc_info=True,
            )
            return 0

    #: Items per delete in :meth:`prune_items_rows`, so one predicate stays a bounded size.
    _PRUNE_ITEMS_PER_DELETE = 256

    def prune_items_rows(self, tier: str, keep_by_item: Mapping[str, AbstractSet[str]]) -> int:
        """:meth:`prune_episode_rows` for every item in ``keep_by_item`` with one delete per
        :attr:`_PRUNE_ITEMS_PER_DELETE` items, the same rows removed.

        Each LanceDB delete writes a deletion file and a version and costs native memory: one per
        item and tier was 538 deletes for 179 changed items on ing39 (batch 5 row 48), about
        2 MiB each on aux. The predicate is the per-item ones joined by OR, so an id kept for
        one item never keeps another item's row."""
        table = self._open_if_exists(tier) if keep_by_item else None
        if table is None:
            return 0
        clauses = []
        for item in sorted(keep_by_item):
            ep = self._sql_str(item)
            keep_ids = keep_by_item[item]
            if keep_ids:
                keep = ", ".join(f"'{self._sql_str(k)}'" for k in sorted(keep_ids))
                clauses.append(f"(episode_id = '{ep}' AND id NOT IN ({keep}))")
            else:
                clauses.append(f"(episode_id = '{ep}')")
        removed = 0
        step = self._PRUNE_ITEMS_PER_DELETE
        for start in range(0, len(clauses), step):
            try:
                before = int(table.count_rows())
                table.delete(" OR ".join(clauses[start : start + step]))
                removed += max(0, before - int(table.count_rows()))
            except Exception:  # noqa: BLE001 - a prune failure must not fail the build
                logger.warning(
                    "prune_items_rows: delete failed for tier=%s (%d item(s)); stale rows from "
                    "a superseded run may remain until a full reindex",
                    tier,
                    len(clauses[start : start + step]),
                    exc_info=True,
                )
        return removed

    def delete(self, doc_id: str, tier: Tier) -> None:
        """Delete a document by id; ``tier="all"`` removes from every table.

        ``"all"`` INCLUDES THE KEYWORD-ONLY TIER, and it did not until 2026-10-03: it resolved to
        `DENSE_TIERS` — `("segment", "insight", "aux")` — so a source-language row in
        `segments_nonen` survived a delete-all while this docstring already promised otherwise.
        Everything built on "delete-all clears this id" inherited that: a withdrawal, a reindex, an
        episode removal each left non-English rows searchable with no trace.

        Found by `tests/search_backend_contract.py` run against both implementations — the
        in-memory fake deleted from every tier it had, the real backend did not, and a contract
        that both must satisfy is what turned the disagreement into a failing test. No hand-written
        fake had ever reproduced it, because each fake was written to match the code rather than
        the promise.
        """
        tiers = (*self.DENSE_TIERS, *self.KEYWORD_ONLY_TIERS) if tier == "all" else (tier,)
        for t in tiers:
            table = self._open_if_exists(t)
            if table is not None:
                table.delete(f"id = '{self._sql_str(doc_id)}'")

    #: Report key per physical tier. Named rather than derived from the tier string because
    #: `segments`/`insights` are READ BY `m0002`'s verify step and must not be renamed.
    _HEALTH_KEYS = {
        "segment": "segments",
        "insight": "insights",
        "aux": "aux",
        "segment_nonen": "segments_nonen",
    }

    def health(self) -> Dict:
        """Return backend status + per-table row counts, for EVERY tier this backend has.

        DERIVED FROM THE TIER LIST, not three hardcoded lookups, and that is the fix. It reported
        `segment` / `insight` / `aux` by name and never `segment_nonen`, so a corpus whose only
        indexed content was non-English looked like a corpus with nothing indexed — in the one
        place an operator goes to check. Same blind spot as `delete(tier="all")` had, found the
        same way: `tests/search_backend_contract.py` run against both the in-memory fake and this
        backend, where the two disagreed about whether a populated tier is reported.

        Deriving it means the next tier is counted on the day it is added rather than the day
        somebody notices.
        """
        try:
            counts: Dict[str, int] = {}
            for tier in (*self.DENSE_TIERS, *self.KEYWORD_ONLY_TIERS):
                table = self._open_if_exists(tier)
                counts[self._HEALTH_KEYS.get(tier, tier)] = (
                    int(table.count_rows()) if table is not None else 0
                )
            return {"status": "ok", **counts}
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": str(exc)}


def stored_schema_version(lance_path: Path | str) -> Optional[int]:
    """Schema version recorded in a lance index's ``index_meta.json``.

    ``None`` when no index/meta exists; ``1`` for a pre-versioning index (meta present
    but no ``schema_version`` key — the initial #855 layout, before this field existed).
    """
    import json
    import os

    # py/path-injection sanitiser chain (same as read_index_meta): resolve the corpus
    # dir, confine the CONSTANT "index_meta.json" subpath under it, then normalise. The
    # filename literal mirrors LanceDBBackend.INDEX_META_FILE (kept literal so this stays
    # correct when callers monkeypatch the backend class in tests).
    root_res = safe_resolve_directory(Path(lance_path))
    if root_res is None:
        return None
    root_s = os.path.normpath(str(root_res))
    verified = safe_relpath_under_corpus_root(root_res, "index_meta.json")
    if not verified:
        return None
    meta_path = normpath_if_under_root(os.path.normpath(verified), root_s)
    if not meta_path:
        return None
    # codeql[py/path-injection] -- meta_path via normpath_if_under_root (Type 1).
    if not os.path.isfile(meta_path):
        return None
    try:
        # codeql[py/path-injection] -- meta_path via normpath_if_under_root (Type 1).
        with open(meta_path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    v = data.get("schema_version")
    return int(v) if isinstance(v, int) else 1


def lance_index_is_stale(lance_path: Path | str) -> bool:
    """True when a lance index dir exists but its schema predates the code's.

    A stale index lacks columns the current read path expects (e.g. ``publish_date``),
    so read paths must skip it (reporting no_index, since there is no fallback) and
    (re)index moments must rebuild it rather than upsert into the incompatible schema.

    Requires *positive evidence* of an older schema: an existing ``index_meta.json``
    whose version is below the code's. A missing/unreadable meta is treated as
    not-stale — a real build always writes meta, so an absent one is an ambiguous
    partial/empty dir (the build path's own "already exists" no-op handles that), and
    the read path's try/except still reports no_index if such an index can't serve.
    """
    p = safe_resolve_directory(Path(lance_path))
    if p is None or not Path(p).is_dir():
        return False
    v = stored_schema_version(lance_path)
    return v is not None and v < LANCE_SCHEMA_VERSION
