"""``index --retrain-indices``: the one place a vector index is retrained (batch 5 row 39).

A build creates only missing indices, so an IVF index trained on N rows serves on as the table
grows; at 2N the build warns. The retrain costs what the old every-night rebuild did (+1.5 GiB
native on ing39), so the operator runs it as a one-off with memory: it recreates every index of
the existing tables, under the index write lock, without walking the corpus or loading a model.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Tuple
from unittest.mock import patch

import pytest

from podcast_scraper.search import cli_handlers
from podcast_scraper.search.backend import SegmentDocument
from podcast_scraper.search.hybrid_search import lance_index_dir

pytestmark = [pytest.mark.integration]

lancedb = pytest.importorskip("lancedb")

from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402

LOG = logging.getLogger("test")


def _index(corpus: Path, rows: int) -> LanceDBBackend:
    b = LanceDBBackend(str(lance_index_dir(corpus)), embed_dim=4)
    b.upsert_segments(
        [
            SegmentDocument(
                id=f"s{i}",
                text=f"row {i}",
                show_id="A",
                episode_id="ep1",
                start_time=0.0,
                end_time=1.0,
                embedding=[((i * k) % 97) / 97.0 for k in (1, 3, 7, 11)],
            )
            for i in range(rows)
        ]
    )
    b.write_index_meta("m")
    b.create_indices()
    return b


def _recording(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[str, Any]]:
    made: List[Tuple[str, Any]] = []
    real = LanceDBBackend.create_indices

    def create_indices(self: LanceDBBackend, rebuild: frozenset = frozenset()) -> None:
        made.append(("create_indices", rebuild))
        real(self, rebuild=rebuild)

    monkeypatch.setattr(LanceDBBackend, "create_indices", create_indices)
    monkeypatch.setattr(LanceDBBackend, "compact", lambda self: made.append(("compact", None)))
    return made


def test_it_recreates_every_index_without_a_walk(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("PODCAST_SEARCH_EXACT_VECTORS", raising=False)
    monkeypatch.delenv("PODCAST_SEARCH_INDEX_DIR", raising=False)
    n = LanceDBBackend._MIN_VECTOR_INDEX_ROWS + 44
    b = _index(tmp_path, n)
    b.upsert_segments(
        [
            SegmentDocument(
                id=f"t{i}",
                text="more",
                show_id="A",
                episode_id="ep2",
                start_time=0.0,
                end_time=1.0,
                embedding=[0.5, 0.5, 0.5, 0.5],
            )
            for i in range(n)
        ]
    )
    made = _recording(monkeypatch)
    args = cli_handlers.parse_index_argv(["--output-dir", str(tmp_path), "--retrain-indices"])
    with patch.object(cli_handlers, "index_corpus", side_effect=AssertionError("walked")):
        assert cli_handlers.run_index_cli(args, LOG) == 0
    every = frozenset((*LanceDBBackend.DENSE_TIERS, *LanceDBBackend.KEYWORD_ONLY_TIERS))
    assert made == [("compact", None), ("create_indices", every)]
    assert (b.read_index_meta() or {})["vector_trained_rows"] == {"segment": 2 * n}


@pytest.mark.parametrize("other", ["--rebuild", "--stats"])
def test_it_runs_alone(tmp_path: Path, other: str) -> None:
    args = cli_handlers.parse_index_argv(
        ["--output-dir", str(tmp_path), "--retrain-indices", other]
    )
    assert cli_handlers.run_index_cli(args, LOG) == cli_handlers.EXIT_INVALID_ARGS


def test_without_an_index_there_is_nothing_to_retrain(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("PODCAST_SEARCH_INDEX_DIR", raising=False)
    args = cli_handlers.parse_index_argv(["--output-dir", str(tmp_path), "--retrain-indices"])
    assert cli_handlers.run_index_cli(args, LOG) == cli_handlers.EXIT_NO_ARTIFACTS


def test_it_waits_for_the_index_write_lock(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("PODCAST_SEARCH_INDEX_DIR", raising=False)
    monkeypatch.setenv("PODCAST_INDEX_LOCK_WAIT_SECONDS", "0")
    _index(tmp_path, 10)
    from podcast_scraper.search.indexer import _index_write_lock

    held = _index_write_lock(tmp_path)
    held.acquire()
    try:
        args = cli_handlers.parse_index_argv(["--output-dir", str(tmp_path), "--retrain-indices"])
        assert cli_handlers.run_index_cli(args, LOG) == cli_handlers.EXIT_INDEX_BUSY
    finally:
        held.release()
