"""LanceDB index statistics (ADR-099 / #995) — replaces the retired FAISS stats reader.

Aggregates row counts, doc-type breakdown, and indexed feeds from the two-tier LanceDB index
(``segment`` / ``insight`` / ``aux`` tables) so the ``cli index --stats`` command and the
``GET /api/index/stats`` route can report on the single LanceDB index.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import AbstractSet, Dict, List, Optional

from .. import perf_cache
from .backends.lancedb_backend import LanceDBBackend

# segment/insight rows have an implicit doc_type (the tier); aux rows carry their own.
_TIER_DEFAULT_DOC_TYPE = {"segment": "transcript", "insight": "insight"}

# Reading stats does a FULL per-tier row scan (count_rows + doc_type/feed
# aggregation) — ~100ms+ on a 99-episode index — and only changes on reindex.
# Cached via the central perf_cache keyed on the lance-dir mtime (reindex signal).
_CACHE_NS = "index_stats"


def clear_index_stats_cache() -> None:
    """Drop the in-process index-stats cache (tests / explicit reindex hooks)."""
    perf_cache.clear(_CACHE_NS)


@dataclass
class LanceIndexStats:
    """Mirror of the retired FAISS ``IndexStats`` shape, read from the LanceDB index."""

    total_vectors: int = 0
    doc_type_counts: Dict[str, int] = field(default_factory=dict)
    feeds_indexed: List[str] = field(default_factory=list)
    #: ``doc_type_counts`` per ``show_id`` (``""`` for rows naming none), from the same scan: the
    #: route screens the totals by feed for a viewer who does not see review (RFC-138 §3).
    counts_by_feed: Dict[str, Dict[str, int]] = field(default_factory=dict)
    embedding_model: Optional[str] = None
    embedding_provider: Optional[str] = None
    embedding_dim: Optional[int] = None
    last_updated: Optional[str] = None
    index_size_bytes: int = 0


def _dir_size(p: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def read_lance_index_stats(lance_dir: Path | str) -> Optional[LanceIndexStats]:
    """Return aggregate stats for the LanceDB index at *lance_dir*, or ``None`` if absent.

    Cached (central perf_cache, ``index_stats`` namespace) keyed on the lance-dir
    mtime — the full per-tier scan below only re-runs after a reindex.
    """
    p = Path(lance_dir)
    if not p.is_dir():
        return None
    stats: Optional[LanceIndexStats] = perf_cache.get_or_compute(
        _CACHE_NS,
        str(p.resolve()),
        perf_cache.lance_mtime(p),
        lambda: _read_lance_index_stats_uncached(p),
    )
    return stats


def _read_lance_index_stats_uncached(p: Path) -> Optional[LanceIndexStats]:
    try:
        be = LanceDBBackend(str(p))
    except Exception:
        return None
    meta = be.read_index_meta() or {}
    st = LanceIndexStats(
        embedding_model=meta.get("embedding_model"),
        embedding_dim=meta.get("embed_dim"),
    )
    feeds: set[str] = set()
    for tier in ("segment", "insight", "aux"):
        tbl = be._open_if_exists(tier)
        if tbl is None:
            continue
        n = tbl.count_rows()
        st.total_vectors += n
        cols = [c for c in ("doc_type", "show_id") if c in tbl.schema.names]
        if not cols:
            dt = _TIER_DEFAULT_DOC_TYPE.get(tier, tier)
            st.doc_type_counts[dt] = st.doc_type_counts.get(dt, 0) + n
            nofeed = st.counts_by_feed.setdefault("", {})
            nofeed[dt] = nofeed.get(dt, 0) + n
            continue
        for r in tbl.search().limit(max(n, 1)).select(cols).to_list():
            dt = r.get("doc_type") or _TIER_DEFAULT_DOC_TYPE.get(tier, tier)
            st.doc_type_counts[dt] = st.doc_type_counts.get(dt, 0) + 1
            sid = r.get("show_id")
            if sid:
                feeds.add(str(sid))
            per = st.counts_by_feed.setdefault(str(sid) if sid else "", {})
            per[dt] = per.get(dt, 0) + 1
    st.feeds_indexed = sorted(feeds)
    try:
        st.last_updated = (
            datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )
    except OSError:
        pass
    st.index_size_bytes = _dir_size(p)
    return st


def read_lance_doc_type_by_month(
    lance_dir: Path | str, *, shows: Optional[AbstractSet[str]] = None
) -> Dict[str, Dict[str, int]]:
    """Aggregate index rows into ``month (YYYY-MM) -> {doc_type: count}``.

    Buckets every indexed document by its ``publish_date`` month and ``doc_type``
    (segment/insight rows fall back to the tier's implicit type). Rows without a
    parseable ``publish_date`` are skipped. Powers the Index section's
    document-types-over-time chart (publish month — the only per-row date the
    index carries). Returns ``{}`` when the index is absent/unreadable.

    ``shows``: count only the rows of these feeds (stripped ``show_id``) and the rows naming
    none, as ``/index/stats`` totals them for a viewer who does not see review (RFC-138 §3).
    """
    p = Path(lance_dir)
    if not p.is_dir():
        return {}
    try:
        be = LanceDBBackend(str(p))
    except Exception:
        return {}
    out: Dict[str, Dict[str, int]] = {}
    for tier in ("segment", "insight", "aux"):
        tbl = be._open_if_exists(tier)
        if tbl is None:
            continue
        n = tbl.count_rows()
        if n <= 0 or "publish_date" not in tbl.schema.names:
            continue
        cols = [c for c in ("doc_type", "publish_date", "show_id") if c in tbl.schema.names]
        for r in tbl.search().limit(n).select(cols).to_list():
            show = str(r.get("show_id") or "").strip()
            if shows is not None and show and show not in shows:
                continue
            pd = r.get("publish_date")
            if not isinstance(pd, str) or len(pd) < 7:
                continue
            month = pd[:7]
            if not (month[:4].isdigit() and month[4] == "-" and month[5:7].isdigit()):
                continue
            dt = r.get("doc_type") or _TIER_DEFAULT_DOC_TYPE.get(tier, tier)
            bucket = out.setdefault(month, {})
            bucket[dt] = bucket.get(dt, 0) + 1
    return out
