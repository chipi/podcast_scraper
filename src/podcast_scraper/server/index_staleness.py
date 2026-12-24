"""Vector index staleness heuristics for viewer API (GitHub #507)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from podcast_scraper import config
from podcast_scraper.providers.ml.model_registry import ModelRegistry
from podcast_scraper.utils.corpus_episode_paths import corpus_search_parent_hint

logger = logging.getLogger(__name__)

# Slack so clock / filesystem granularity does not false-positive staleness.
_STALE_AFTER_INDEX_SEC = 1.0

REASON_ARTIFACTS_NEWER = "artifacts_newer_than_index"
REASON_NO_INDEX_BUT_METADATA = "no_index_but_metadata"
REASON_EMBEDDING_MODEL_MISMATCH = "embedding_model_mismatch"
REASON_EMBEDDING_PROVIDER_MISMATCH = "embedding_provider_mismatch"
REASON_CORPUS_SEARCH_PARENT_HINT = "corpus_search_parent_hint"
REASON_MULTI_FEED_BATCH_INCOMPLETE = "multi_feed_batch_incomplete"
REASON_CORPUS_INDEX_FAILED = "corpus_index_failed"


def _parse_index_last_updated_epoch(iso_str: str) -> Optional[float]:
    s = (iso_str or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _epoch_to_utc_iso(epoch: float) -> str:
    dt = datetime.fromtimestamp(epoch, tz=timezone.utc).replace(microsecond=0)
    return dt.isoformat().replace("+00:00", "Z")


def _source_state() -> Dict[str, Any]:
    """``intents.index_source_state`` on the corpus's read-only connection: the rows that stand
    for the metadata files' mtimes, their presence and ``corpus_run_summary.json``, which this
    module read before (plan row 22 search M5)."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.viewer import Viewer

    with read_connection(corpus_ro_engine()) as conn:
        return intents.index_source_state(conn, viewer=Viewer.ADMIN)


@dataclass(frozen=True)
class IndexStalenessFields:
    """Extra fields merged into ``GET /api/index/stats`` responses."""

    reindex_recommended: bool
    reindex_reasons: List[str]
    artifact_newest_mtime: Optional[str]
    search_root_hints: List[str]


def compute_index_staleness(
    corpus_root: Path,
    *,
    index_available: bool,
    index_reason: Optional[str],
    index_last_updated: Optional[str],
    index_embedding_model: Optional[str],
    embedding_model_query: Optional[str],
    index_embedding_provider: Optional[str] = None,
    embedding_provider_query: Optional[str] = None,
) -> IndexStalenessFields:
    """Derive staleness flags for a resolved corpus root."""
    hints = corpus_search_parent_hint(corpus_root)
    reasons: List[str] = []
    if hints:
        reasons.append(REASON_CORPUS_SEARCH_PARENT_HINT)

    state = _source_state()
    newest = state["newest"]
    artifact_epoch = newest.timestamp() if newest is not None else None
    artifact_iso = _epoch_to_utc_iso(artifact_epoch) if artifact_epoch is not None else None

    recommend = False

    # overall_ok is false for a failed feed or a failed index build; each has its own reason, and
    # only the index's says the index is stale (the Database session, 2026-12-24).
    index_failed = state.get("index_failed") is True
    if index_failed:
        reasons.append(REASON_CORPUS_INDEX_FAILED)
        recommend = True
    if state["batch_ok"] is False and (not index_failed or state.get("feeds_failed") is True):
        reasons.append(REASON_MULTI_FEED_BATCH_INCOMPLETE)

    if not index_available:
        if state["has_items"] and index_reason in ("no_index", "load_failed"):
            reasons.append(REASON_NO_INDEX_BUT_METADATA)
            recommend = True
        return IndexStalenessFields(
            reindex_recommended=recommend,
            reindex_reasons=sorted(set(reasons)),
            artifact_newest_mtime=artifact_iso,
            search_root_hints=hints,
        )

    index_epoch = _parse_index_last_updated_epoch(index_last_updated or "")
    if (
        artifact_epoch is not None
        and index_epoch is not None
        and artifact_epoch > index_epoch + _STALE_AFTER_INDEX_SEC
    ):
        reasons.append(REASON_ARTIFACTS_NEWER)
        recommend = True
    elif artifact_epoch is not None and index_epoch is None:
        reasons.append(REASON_ARTIFACTS_NEWER)
        recommend = True

    cfg = config.Config()
    expected = (
        embedding_model_query.strip()
        if embedding_model_query and embedding_model_query.strip()
        else cfg.vector_embedding_model
    )
    idx_model = (index_embedding_model or "").strip()
    if idx_model and expected:
        try:
            resolved_idx = ModelRegistry.resolve_evidence_model_id(idx_model)
            resolved_exp = ModelRegistry.resolve_evidence_model_id(expected)
            models_differ = resolved_idx != resolved_exp
        except ValueError:
            models_differ = idx_model != expected.strip()
        if models_differ:
            reasons.append(REASON_EMBEDDING_MODEL_MISMATCH)
            recommend = True

    expected_provider = (
        embedding_provider_query.strip()
        if embedding_provider_query and embedding_provider_query.strip()
        else cfg.vector_embedding_provider
    )
    idx_provider = (index_embedding_provider or "sentence_transformers").strip()
    # Compare only when caller / config explicitly named a provider; an absent
    # query falls back to config so this still fires when profile diverges from index.
    if expected_provider and idx_provider and idx_provider != expected_provider:
        reasons.append(REASON_EMBEDDING_PROVIDER_MISMATCH)
        recommend = True

    return IndexStalenessFields(
        reindex_recommended=recommend,
        reindex_reasons=sorted(set(reasons)),
        artifact_newest_mtime=artifact_iso,
        search_root_hints=hints,
    )
