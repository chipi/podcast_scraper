"""Batch 5 P1: a queued index job builds with the settings the nightly builds with.

The nightly's index child gets the pipeline's whole Config (the corpus's profile, then its
operator YAML). A queued ``corpus_reindex`` job runs ``index`` with only an argv, so the argv
carries the corpus's ``--profile`` and the operator YAML as ``--config``, resolved as a pipeline
job's argv resolves them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from podcast_scraper import config
from podcast_scraper.search import cli_handlers
from podcast_scraper.server import jobs

pytestmark = [pytest.mark.unit]

_INDEX_KEYS = (
    "vector_embedding_model",
    "vector_embedding_provider",
    "vector_embedding_endpoint",
    "vector_chunk_size_tokens",
    "vector_chunk_overlap_tokens",
    "vector_upsert_batch_size",
    "vector_index_types",
    "vector_index_path",
    "topic_cluster_threshold",
)


def test_the_argv_names_the_corpus_profile_and_operator_yaml(tmp_path: Path) -> None:
    yaml = tmp_path / "viewer_operator.yaml"
    yaml.write_text("profile: prod_dgx_full\nmax_concurrent_pipeline_jobs: 1\n", encoding="utf-8")
    argv = jobs.build_reindex_argv(tmp_path, rebuild=True, operator_yaml=yaml)
    assert argv[argv.index("--profile") + 1] == "prod_dgx_full"
    assert argv[argv.index("--config") + 1] == str(yaml)
    assert "--rebuild" in argv and "--with-clusters" in argv


def test_without_a_profile_line_the_env_default_is_the_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.server import profile_presets

    monkeypatch.setattr(profile_presets, "env_default_profile", lambda: "cloud_thin")
    yaml = tmp_path / "viewer_operator.yaml"
    yaml.write_text("max_concurrent_pipeline_jobs: 1\n", encoding="utf-8")
    argv = jobs.build_reindex_argv(tmp_path, operator_yaml=yaml)
    assert argv[argv.index("--profile") + 1] == "cloud_thin"


def test_a_missing_operator_yaml_is_not_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.server import profile_presets

    monkeypatch.setattr(profile_presets, "env_default_profile", lambda: None)
    argv = jobs.build_reindex_argv(tmp_path, operator_yaml=tmp_path / "viewer_operator.yaml")
    assert "--config" not in argv and "--profile" not in argv


def test_the_queued_index_resolves_what_a_pipeline_config_does(tmp_path: Path) -> None:
    yaml = tmp_path / "viewer_operator.yaml"
    yaml.write_text(
        "profile: prod_dgx_full\nvector_chunk_size_tokens: 256\ntopic_cluster_threshold: 0.65\n",
        encoding="utf-8",
    )
    argv = jobs.build_reindex_argv(tmp_path, operator_yaml=yaml)
    args = cli_handlers.parse_index_argv(argv[argv.index("index") + 1 :])
    queued = cli_handlers._minimal_vector_config(
        args.output_dir, config_path=args.config, profile=args.profile
    )
    payload: Dict[str, Any] = {
        "rss_url": "https://example.com/feed.xml",
        "output_dir": str(tmp_path),
        "profile": "prod_dgx_full",
    }
    payload.update((k, v) for k, v in config.load_config_file(str(yaml)).items() if k != "profile")
    pipeline = config.Config(**payload)
    assert {k: getattr(queued, k) for k in _INDEX_KEYS} == {
        k: getattr(pipeline, k) for k in _INDEX_KEYS
    }
    assert (queued.vector_chunk_size_tokens, queued.topic_cluster_threshold) == (256, 0.65)
