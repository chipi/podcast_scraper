"""A refused index build is a failed ``index`` run (batch 5 item 0h).

``index_corpus`` keeps a two-tier build's exception, or a lock give-up, as ``stats.errors`` and
returns, because an in-pipeline caller logs it and carries on. The ``index`` verb is what a queued
``corpus_reindex`` job, reindex-prod and a rehearsal rebuild run, and it exited 0 over that, so a
refused build (a schema behind the code, a missing GI hook) read as a clean one. It still runs its
clusters and ``corpus_indexed`` hooks as before; only its exit says the build failed. (The batch
finalize runs ``search.reindex``, which already exits 1 over the same errors.)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, List

import pytest

from podcast_scraper.search import cli_handlers, indexer, two_tier_rows


def _args(corpus: Path, **extra: Any) -> argparse.Namespace:
    return argparse.Namespace(
        output_dir=str(corpus),
        vector_index_path=None,
        embedding_model=None,
        vector_index_types=None,
        stats=False,
        rebuild=False,
        **extra,
    )


@pytest.fixture
def refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def build(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("schema 'corpus' is at revision corpus_0039, behind head corpus_0042")

    monkeypatch.setattr(two_tier_rows, "build_index_from_corpus_rows", build)


def test_a_refused_two_tier_build_exits_non_zero(refused: None, tmp_path: Path) -> None:
    code = cli_handlers.run_index_cli(_args(tmp_path), logging.getLogger("t_refused"))
    assert code == cli_handlers.EXIT_INDEX_FAILED


def test_a_refused_build_still_runs_the_clusters_and_hooks_then_fails(
    refused: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper import stage_hooks
    from podcast_scraper.search import groupings

    ran: List[str] = []

    def clusters(root: Any, **_kwargs: Any) -> dict:
        ran.append("clusters")
        return {}

    monkeypatch.setattr(groupings, "build_topic_clusters_for_corpus", clusters)
    monkeypatch.setattr(stage_hooks, "corpus_indexed", lambda root: ran.append("hooks"))
    code = cli_handlers.run_index_cli(
        _args(tmp_path, with_clusters=True), logging.getLogger("t_refused")
    )
    assert (code, ran) == (cli_handlers.EXIT_INDEX_FAILED, ["clusters", "hooks"])


def test_a_lock_give_up_is_busy_as_index_two_tier_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stats = indexer.IndexRunStats()
    stats.errors.append("index: gave up after 600s waiting for x.lock")
    stats.lock_gave_up = True
    monkeypatch.setattr(cli_handlers, "index_corpus", lambda *a, **k: stats)
    code = cli_handlers.run_index_cli(_args(tmp_path), logging.getLogger("t_busy"))
    assert code == cli_handlers.EXIT_INDEX_BUSY
