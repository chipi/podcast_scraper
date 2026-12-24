"""A run whose corpus index build failed recommends a reindex, under its own reason.

The run summary says ``overall_ok: false`` and ``corpus_index: "failed"`` after a failed build
(the Database session's ask, 2026-12-24). That is not "the batch was incomplete": the feeds may
all have run, and the index is what is stale. The corpus side (``intents.index_source_state``) is
stubbed here; the intent has its own test against the database.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pytest

from podcast_scraper.server import index_staleness
from podcast_scraper.server.index_staleness import (
    compute_index_staleness,
    REASON_CORPUS_INDEX_FAILED,
    REASON_MULTI_FEED_BATCH_INCOMPLETE,
)

pytestmark = [pytest.mark.integration]


def _staleness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    batch_ok: Optional[bool],
    index_failed: Optional[bool],
    feeds_failed: Optional[bool],
    index_available: bool = True,
) -> Any:
    state = {
        "newest": None,
        "has_items": True,
        "batch_ok": batch_ok,
        "index_failed": index_failed,
        "feeds_failed": feeds_failed,
    }
    monkeypatch.setattr(index_staleness, "_source_state", lambda: state)
    return compute_index_staleness(
        tmp_path,
        index_available=index_available,
        index_reason=None if index_available else "index_load_skipped",
        index_last_updated="2099-01-01T00:00:00Z" if index_available else None,
        index_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        embedding_model_query=None,
    )


@pytest.mark.parametrize("index_available", [True, False])
def test_a_failed_index_recommends_a_reindex_under_its_own_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index_available: bool
) -> None:
    """The last good index may still load, or none may: either way the build that should have
    replaced it failed."""
    st = _staleness(
        monkeypatch,
        tmp_path,
        batch_ok=False,
        index_failed=True,
        feeds_failed=False,
        index_available=index_available,
    )
    assert st.reindex_recommended is True
    assert REASON_CORPUS_INDEX_FAILED in st.reindex_reasons
    assert REASON_MULTI_FEED_BATCH_INCOMPLETE not in st.reindex_reasons


def test_a_failed_feed_and_a_failed_index_name_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = _staleness(monkeypatch, tmp_path, batch_ok=False, index_failed=True, feeds_failed=True)
    assert st.reindex_recommended is True
    assert REASON_CORPUS_INDEX_FAILED in st.reindex_reasons
    assert REASON_MULTI_FEED_BATCH_INCOMPLETE in st.reindex_reasons


def test_a_failed_feed_alone_is_still_batch_incomplete_and_recommends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = _staleness(monkeypatch, tmp_path, batch_ok=False, index_failed=False, feeds_failed=True)
    assert st.reindex_recommended is False
    assert REASON_MULTI_FEED_BATCH_INCOMPLETE in st.reindex_reasons
    assert REASON_CORPUS_INDEX_FAILED not in st.reindex_reasons


def test_a_clean_run_names_neither(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st = _staleness(monkeypatch, tmp_path, batch_ok=True, index_failed=False, feeds_failed=False)
    assert st.reindex_recommended is False
    assert REASON_CORPUS_INDEX_FAILED not in st.reindex_reasons
    assert REASON_MULTI_FEED_BATCH_INCOMPLETE not in st.reindex_reasons
