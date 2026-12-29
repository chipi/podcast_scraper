"""The theme build's callers over a placed index and over rows (plan row 24, database 2026-12-02).

- With ``PODCAST_SEARCH_INDEX_DIR`` the index is outside the corpus dir (cut-over step 4): the
  single-feed finalize and the multi-feed batch hand the builder no ``index_dir``, so it resolves
  the index through ``lance_index_dir`` and builds from the placed one.
- Over rows there is no ``search/topic_clusters.json``: the empty-delta skip gate reads the
  published theme build's recorded embedding model instead, so an empty-delta nightly does not
  rebuild every theme.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection

from podcast_scraper import stage_hooks
from podcast_scraper.db import settings
from podcast_scraper.db.importers.corpus_groupings import Groupings, publish_groupings, THEMES
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.search.hybrid_search import lance_index_dir, SEARCH_INDEX_DIR_ENV
from podcast_scraper.workflow import corpus_operations, orchestration
from podcast_scraper.workflow.corpus_operations import MultiFeedFeedResult
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401
from tests.unit.podcast_scraper.workflow.test_corpus_indexed_hook import _Cfg


def _placed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str = "m-1") -> Path:
    """An index placed outside the corpus dir, as cut-over step 4 places it."""
    placed = tmp_path / "elsewhere" / "lance_index"
    placed.mkdir(parents=True)
    (placed / "index_meta.json").write_text(json.dumps({"embedding_model": model}))
    monkeypatch.setenv(SEARCH_INDEX_DIR_ENV, str(placed))
    return placed


def _builder(read: List[Path]) -> Any:
    """The builder's contract after ingestion's change: an ``index_dir`` names the search dir
    whose ``lance_index`` it reads; none means ``lance_index_dir``."""

    def build(output_dir: Any, **kwargs: Any) -> Dict[str, Any]:
        given = kwargs.get("index_dir")
        read.append(
            Path(given) / "lance_index" if given is not None else lance_index_dir(Path(output_dir))
        )
        return {"cluster_count": 0}

    return build


def test_the_single_feed_finalize_builds_themes_from_the_placed_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    placed = _placed(tmp_path, monkeypatch)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    read: List[Path] = []
    with patch("podcast_scraper.search.groupings.build_topic_clusters_for_corpus", _builder(read)):
        orchestration._maybe_build_topic_clusters_after_index(str(corpus), SimpleNamespace())
    assert read == [placed]


def test_the_multi_feed_batch_builds_themes_from_the_placed_index(
    over_rows: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    placed = _placed(tmp_path, monkeypatch)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    read: List[Path] = []
    cfg: Any = _Cfg(vector_search=True, rss_url="https://feeds.example/a.xml")
    result = MultiFeedFeedResult(
        feed_url="https://feeds.example/a.xml",
        ok=True,
        error=None,
        episodes_processed=1,
        finished_at="2026-12-02T12:00:00Z",
    )
    with (
        patch("podcast_scraper.workflow.orchestration._maybe_spawn_enrichment_after_pipeline"),
        patch("podcast_scraper.corpus_delta.compute_corpus_delta", side_effect=OSError("no")),
        patch("podcast_scraper.search.reindex.run_index_in_subprocess", return_value=True),
        patch("podcast_scraper.search.groupings.build_topic_clusters_for_corpus", _builder(read)),
        patch.object(stage_hooks, "corpus_indexed"),
        patch.object(stage_hooks, "batch_finalized"),
    ):
        corpus_operations.finalize_multi_feed_batch(str(corpus), cfg, [result])
    assert read == [placed]


def _publish_themes(url: str, model: str) -> None:  # noqa: F811
    doc = {
        "model": model,
        "fingerprint": "fp-1",
        "cluster_count": 3,
        "topic_count": 7,
        "singletons": 1,
        "clusters": [],
    }
    engine = create_engine(normalize_url(url))
    with engine.begin() as db:
        publish_groupings(db, Groupings(payloads={THEMES: doc}))
    engine.dispose()


@pytest.mark.parametrize("model, skipped", [("m-1", True), ("m-2", False)])
def test_over_rows_an_empty_delta_skips_the_theme_build_while_the_model_is_the_same(
    pipeline_db: None,  # noqa: F811
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    skipped: bool,
) -> None:
    from podcast_scraper.db import engines

    monkeypatch.setenv(settings.ENV_CORPUS_RO_URL, url)
    engines.reset_engines()
    placed = _placed(tmp_path, monkeypatch, model=model)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _publish_themes(url, "m-1")
    assert not (corpus / "search" / "topic_clusters.json").exists()
    read: List[Path] = []
    metrics = SimpleNamespace()
    with patch("podcast_scraper.search.groupings.build_topic_clusters_for_corpus", _builder(read)):
        orchestration._maybe_build_topic_clusters_after_index(
            str(corpus), metrics, delta=SimpleNamespace(is_empty=True)
        )
    if skipped:
        assert read == []
        assert vars(metrics) == {
            "topic_clusters_built": True,
            "topic_clusters_skipped_delta_empty": True,
            "topic_cluster_count": 3,
            "topic_cluster_topic_count": 7,
            "topic_cluster_singletons": 1,
        }
    else:
        assert read == [placed]
