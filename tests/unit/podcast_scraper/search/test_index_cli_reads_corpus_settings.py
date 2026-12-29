"""Batch 5 P1: ``index`` builds with the corpus's own index settings when told them.

A queued index job runs ``index``. It built its Config from the field defaults alone, while the
nightly builds with the corpus's profile and operator YAML, so a reindex from the workbench could
write an index, or themes at a threshold, the nightly then disagrees with. ``--profile`` and
``--config`` give ``index`` those settings in the order a pipeline run resolves them: the
profile's, then the file's, then the flags.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from podcast_scraper import config
from podcast_scraper.search import cli_handlers

pytestmark = [pytest.mark.unit]


def _profile(monkeypatch: pytest.MonkeyPatch, layers: Dict[str, Any]) -> None:
    def resolve(name: str, **_kw: Any) -> Tuple[Dict[str, Any], bool]:
        return (dict(layers), True) if name == "p" else ({}, False)

    monkeypatch.setattr(config, "resolve_profile_layers", resolve)


def test_profile_then_file_then_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _profile(
        monkeypatch,
        {
            "vector_chunk_size_tokens": 200,
            "vector_chunk_overlap_tokens": 20,
            "topic_cluster_threshold": 0.5,
            "vector_embedding_model": "from-profile",
            "summary_provider": "openai",
        },
    )
    yaml = tmp_path / "viewer_operator.yaml"
    yaml.write_text(
        "profile: p\nvector_chunk_size_tokens: 256\ntopic_cluster_threshold: 0.65\n"
        "max_concurrent_pipeline_jobs: 1\n",
        encoding="utf-8",
    )
    cfg = cli_handlers._minimal_vector_config(
        str(tmp_path),
        vector_embedding_model="from-flag",
        config_path=str(yaml),
        profile="p",
    )
    assert cfg.vector_chunk_overlap_tokens == 20
    assert cfg.vector_chunk_size_tokens == 256
    assert cfg.topic_cluster_threshold == 0.65
    assert cfg.vector_embedding_model == "from-flag"
    assert cfg.vector_search is True


def test_a_profile_that_resolves_to_nothing_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _profile(monkeypatch, {})
    with pytest.raises(ValueError, match="'nope'"):
        cli_handlers._minimal_vector_config(str(tmp_path), profile="nope")
    args = cli_handlers.parse_index_argv(["--output-dir", str(tmp_path), "--profile", "nope"])
    assert (
        cli_handlers.run_index_cli(args, logging.getLogger("t")) == cli_handlers.EXIT_INVALID_ARGS
    )


def test_the_themes_step_gets_the_corpus_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper import stage_hooks
    from podcast_scraper.search import groupings, indexer

    _profile(monkeypatch, {"topic_cluster_threshold": 0.61})
    seen: List[Any] = []

    def clusters(root: Any, **kwargs: Any) -> dict:
        seen.append(kwargs.get("threshold"))
        return {}

    monkeypatch.setattr(cli_handlers, "index_corpus", lambda *a, **k: indexer.IndexRunStats())
    monkeypatch.setattr(groupings, "build_topic_clusters_for_corpus", clusters)
    monkeypatch.setattr(stage_hooks, "corpus_indexed", lambda root: None)
    args = cli_handlers.parse_index_argv(
        ["--output-dir", str(tmp_path), "--with-clusters", "--profile", "p"]
    )
    assert isinstance(args, argparse.Namespace)
    assert cli_handlers.run_index_cli(args, logging.getLogger("t")) == cli_handlers.EXIT_SUCCESS
    assert seen == [0.61]
