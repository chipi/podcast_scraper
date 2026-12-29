"""Batch 5 row 45: the multi-feed finalize gives freed memory back before it spawns the index.

The parent waits for the index subprocess in the same memcg (2560m on prod), holding 983 MiB on
12-29. Just before the spawn it logs its memory, runs ``gc.collect`` and
``release_freed_memory`` (``malloc_trim``), and logs it again, so prod's next night gives the
split and what the release returned. Reading /proc must never stop the index.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from podcast_scraper import stage_hooks
from podcast_scraper.utils import memory
from podcast_scraper.workflow import corpus_operations
from podcast_scraper.workflow.corpus_operations import MultiFeedFeedResult
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("over_rows")]


@pytest.fixture(autouse=True)
def _no_batch_finalized_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The extensions' ``batch_finalized`` hooks measure the served rows (Common's naming coverage
    raises when it finds none); this test's batch has none."""
    from podcast_scraper import stage_hooks

    monkeypatch.setattr(stage_hooks, "batch_finalized", lambda _parent: None)



class _Cfg(SimpleNamespace):
    def model_copy(self, update: Any) -> "_Cfg":
        return _Cfg(**{**vars(self), **update})


def _finalize(corpus: Path, calls: List[str], **patches: Any) -> Any:
    cfg: Any = _Cfg(vector_search=True, rss_url="https://feeds.example/a.xml")
    result = MultiFeedFeedResult(
        feed_url="https://feeds.example/a.xml",
        ok=True,
        error=None,
        episodes_processed=1,
        finished_at="2026-12-29T03:00:00Z",
    )

    def spawn(*_a: Any, **_k: Any) -> bool:
        calls.append("spawn")
        return True

    def collect() -> int:
        calls.append("gc")
        return 0

    def report(**_k: Any) -> Dict[str, Optional[int]]:
        calls.append("report")
        return {"rss_anon": 983, "torch": 151, "pyarrow": 30, "lancedb": 10}

    with (
        patch("podcast_scraper.workflow.orchestration._maybe_spawn_enrichment_after_pipeline"),
        patch("podcast_scraper.corpus_delta.compute_corpus_delta", side_effect=OSError("no")),
        patch("podcast_scraper.search.reindex.run_index_in_subprocess", side_effect=spawn),
        patch("podcast_scraper.search.groupings.build_topic_clusters_for_corpus"),
        patch.object(stage_hooks, "corpus_indexed"),
        patch.object(memory, "release_freed_memory", side_effect=lambda: calls.append("trim")),
        patch.object(memory.gc, "collect", side_effect=collect),
        patch.object(memory, "memory_report", side_effect=patches.get("report", report)),
    ):
        return corpus_operations.finalize_multi_feed_batch(str(corpus), cfg, [result])


def test_the_release_runs_before_the_spawn_between_two_reports(tmp_path: Path) -> None:
    calls: List[str] = []
    _finalize(tmp_path, calls)
    assert calls == ["report", "gc", "trim", "report", "spawn"]


def test_both_lines_are_logged_at_info(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        _finalize(tmp_path, [])
    lines = [r for r in caplog.records if "parent memory" in r.getMessage()]
    assert [r.levelno for r in lines] == [logging.INFO, logging.INFO]
    assert "before the corpus index" in lines[0].getMessage()
    assert "RssAnon 983 MiB; mapped: torch 151 MiB" in lines[0].getMessage()
    assert "after gc and malloc_trim" in lines[1].getMessage()


def test_a_failed_proc_read_does_not_stop_the_spawn(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    calls: List[str] = []

    def broken(**_k: Any) -> Any:
        raise OSError("no /proc here")

    with caplog.at_level(logging.INFO):
        _finalize(tmp_path, calls, report=broken)
    assert calls == ["gc", "trim", "spawn"]
    assert any("parent memory unknown" in r.getMessage() for r in caplog.records)
