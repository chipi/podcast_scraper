"""Unit tests for the `index-two-tier` CLI handler (RFC-090 Phase 2 / B)."""

from __future__ import annotations

import logging

import pytest

from podcast_scraper.search import two_tier_indexer, two_tier_rows
from podcast_scraper.search.cli_handlers import (
    EXIT_INDEX_BUSY,
    EXIT_INVALID_ARGS,
    EXIT_SUCCESS,
    parse_index_two_tier_argv,
    run_index_two_tier_cli,
)

pytestmark = pytest.mark.unit
log = logging.getLogger("test")


def test_parse_sets_command_and_defaults():
    args = parse_index_two_tier_argv(["--output-dir", "/c"])
    assert args.command == "index-two-tier"
    assert args.output_dir == "/c" and args.lance_path is None


def test_run_builds_and_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("PODCAST_DATABASE_PIPELINE_RW_URL", "postgresql://u@h/d")
    captured = {}

    def _fake(corpus, lance, **k):
        captured["lance"] = str(lance)
        return two_tier_indexer.TwoTierIndexStats(episodes=2, segments=9, insights=4)

    monkeypatch.setattr(two_tier_rows, "build_index_from_corpus_rows", _fake)
    args = parse_index_two_tier_argv(["--output-dir", str(tmp_path)])
    assert run_index_two_tier_cli(args, log) == EXIT_SUCCESS
    assert captured["lance"].endswith("search/lance_index")  # default co-located path


def test_run_waits_for_the_index_write_lock_and_gives_up_without_building(tmp_path, monkeypatch):
    """A pipeline run's update or the API's rebuild holds the lock ``index_corpus`` takes."""
    from podcast_scraper.search import indexer

    built = []
    monkeypatch.setattr(
        two_tier_rows, "build_index_from_corpus_rows", lambda *a, **k: built.append(a)
    )
    monkeypatch.setenv("PODCAST_INDEX_LOCK_WAIT_SECONDS", "0")
    monkeypatch.setenv("PODCAST_DATABASE_PIPELINE_RW_URL", "postgresql://u@h/d")
    held = indexer._index_write_lock(tmp_path)
    held.acquire()
    try:
        args = parse_index_two_tier_argv(["--output-dir", str(tmp_path)])
        assert run_index_two_tier_cli(args, log) == EXIT_INDEX_BUSY
    finally:
        held.release()
    assert built == []
    args = parse_index_two_tier_argv(["--output-dir", str(tmp_path)])
    monkeypatch.setattr(
        two_tier_rows,
        "build_index_from_corpus_rows",
        lambda *a, **k: two_tier_indexer.TwoTierIndexStats(),
    )
    assert run_index_two_tier_cli(args, log) == EXIT_SUCCESS


def test_every_build_chunks_at_the_configs_sizes_by_default():
    # The pipeline's build passes the config's sizes (indexer.index_corpus); this CLI and the
    # m0002 / m0004 migrations pass none. Each chunk:<scope>:<n> names a span cut at one size, so
    # an index rebuilt at other sizes has other ids than the rows the pipeline writes.
    import inspect

    from podcast_scraper import config

    cfg = config.Config()
    for build in (
        two_tier_indexer.build_two_tier_index,
        two_tier_rows.build_two_tier_index_from_rows,
    ):
        params = inspect.signature(build).parameters
        assert params["target_tokens"].default == cfg.vector_chunk_size_tokens
        assert params["overlap_tokens"].default == cfg.vector_chunk_overlap_tokens


def test_run_requires_output_dir():
    args = parse_index_two_tier_argv(["--output-dir", "/c"])
    args.output_dir = None  # simulate missing
    assert run_index_two_tier_cli(args, log) == EXIT_INVALID_ARGS


def test_run_refuses_a_build_with_no_hook_for_the_corpus_gi_rows(tmp_path, monkeypatch, caplog):
    """The build's refusal (``MissingInsightRowsHook``) exits non-zero naming the hook, rather
    than writing an index with no insights or quotes (database, 2026-11-29)."""
    monkeypatch.setenv("PODCAST_DATABASE_PIPELINE_RW_URL", "postgresql://u@h/d")

    def _refuse(corpus, lance, **k):
        raise two_tier_rows.MissingInsightRowsHook("no index_rows_from_rows stage hook")

    monkeypatch.setattr(two_tier_rows, "build_index_from_corpus_rows", _refuse)
    args = parse_index_two_tier_argv(["--output-dir", str(tmp_path)])
    with caplog.at_level(logging.ERROR):
        assert run_index_two_tier_cli(args, log) == EXIT_INVALID_ARGS
    assert "index_rows_from_rows" in caplog.text


def test_a_build_takes_the_config_files_vector_settings_as_index_corpus_does(tmp_path, monkeypatch):
    """Plan row 22, H3: one Config decides the model, chunk sizes and batch of both builds;
    ``index-two-tier --config`` reads the pipeline's file, the flags override it."""
    from podcast_scraper import config

    monkeypatch.setenv("PODCAST_DATABASE_PIPELINE_RW_URL", "postgresql://u@h/d")
    path = tmp_path / "pipeline.yaml"
    path.write_text(
        "vector_chunk_size_tokens: 120\nvector_chunk_overlap_tokens: 20\n"
        "vector_upsert_batch_size: 77\nfeed_name: ignored\n",
        encoding="utf-8",
    )
    captured = {}

    def _fake(corpus, lance, **k):
        captured.update(k)
        return two_tier_indexer.TwoTierIndexStats()

    monkeypatch.setattr(two_tier_rows, "build_index_from_corpus_rows", _fake)
    args = parse_index_two_tier_argv(["--output-dir", str(tmp_path), "--config", str(path)])
    assert run_index_two_tier_cli(args, log) == EXIT_SUCCESS
    cfg = config.Config(
        rss_url="https://example.com/f",
        vector_chunk_size_tokens=120,
        vector_chunk_overlap_tokens=20,
        vector_upsert_batch_size=77,
    )
    assert {k: captured[k] for k in two_tier_rows.config_build_settings(cfg)} == (
        two_tier_rows.config_build_settings(cfg)
    )
    args = parse_index_two_tier_argv(
        ["--output-dir", str(tmp_path), "--config", str(path), "--upsert-batch-size", "5"]
    )
    assert run_index_two_tier_cli(args, log) == EXIT_SUCCESS
    assert captured["upsert_batch_size"] == 5 and captured["target_tokens"] == 120
