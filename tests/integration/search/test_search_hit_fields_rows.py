"""Plan row 22, item 1, point 2: served from rows, a search hit's ``source_metadata_relative_path``,
``episode_title`` and ``feed_title`` come from the catalog by the hit's episode. The index built
from rows stores none of them, the corpus dir is gone, and neither metadata.json walk runs."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List

import pytest
from sqlalchemy.engine import Connection, Engine

from podcast_scraper.db.viewer import Viewer

pytestmark = [pytest.mark.integration]
pytest.importorskip("lancedb")

from podcast_scraper import perf_cache  # noqa: E402
from podcast_scraper.db import engines  # noqa: E402
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS  # noqa: E402
from podcast_scraper.search import cli_handlers, corpus_search  # noqa: E402
from podcast_scraper.search.backend import ScoredResult  # noqa: E402
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402
from podcast_scraper.search.hybrid_search import _to_search_result  # noqa: E402
from podcast_scraper.search.protocol import SearchResult  # noqa: E402
from tests._corpus_rows import corpus_rows_settled  # noqa: E402
from tests.integration.search.test_two_tier_rows import (  # noqa: E402
    _build,
    _corpus,
    _DIM,
    _Embed,
    engine,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401

_ = engine


def _refuse(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("served from rows, a corpus metadata.json walk ran")


def _hits(lance: Path) -> List[SearchResult]:
    backend = LanceDBBackend(str(lance), embed_dim=_DIM)
    out: List[SearchResult] = []
    for tier in ("segment", "aux"):
        table = backend._open_if_exists(tier)
        assert table is not None
        for n, row in enumerate(table.search().limit(1000).to_list()):
            payload = {k: v for k, v in row.items() if k != "embedding"}
            out.append(
                _to_search_result(ScoredResult(row["id"], 1.0 / (n + 1), n, payload, "rrf", tier))
            )
    return out


@pytest.fixture
def served(engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root, lance = tmp_path / "corpus", tmp_path / "corpus" / "search" / "lance_index"
    _corpus(engine, root)
    _build(engine, root, lance, _Embed())
    for child in root.iterdir():
        if child.name != "search":
            shutil.rmtree(child)

    @contextmanager
    def hold(_engine: Any) -> Iterator[Connection]:
        with engine.connect() as conn:
            yield conn

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: engine)
    monkeypatch.setattr(engines, "read_connection", hold)
    from podcast_scraper.server import catalog_cache

    # The test harness imports the root a catalog read or a search names (tests._corpus_rows);
    # this corpus dir is gone, so the API's own functions read the rows built above.
    monkeypatch.setattr(
        corpus_search,
        "_enrich_lift_and_slice",
        getattr(corpus_search._enrich_lift_and_slice, "__wrapped__"),
    )
    monkeypatch.setattr(corpus_search, "_metadata_relpath_by_scope_from_corpus", _refuse)
    monkeypatch.setattr(cli_handlers, "_backfill_display_titles_from_corpus", _refuse)
    perf_cache.clear()
    with corpus_rows_settled():
        monkeypatch.setattr(catalog_cache, "catalog_token", lambda: "token")
        yield root
    perf_cache.clear()


def test_a_hit_takes_its_path_and_titles_from_the_catalog_with_the_corpus_dir_gone(
    served: Path,
) -> None:
    hits = _hits(served / "search" / "lance_index")
    assert hits and all("episode_title" not in h.metadata for h in hits)
    out = corpus_search._filter_and_enrich(
        hits,
        served,
        types_norm=None,
        feed=None,
        since=None,
        speaker=None,
        topic=None,
        episode_id=None,
        grounded_only=False,
        top_k=1000,
        dedupe_kg_surfaces=False,
        collect_cap=1000,
        viewer=Viewer.ADMIN,
    )
    assert sorted(p.name for p in served.iterdir()) == ["search"]
    seen = {
        (
            r["metadata"]["episode_id"],
            r["metadata"].get("source_metadata_relative_path"),
            r["metadata"].get("episode_title"),
            r["metadata"].get("feed_title"),
        )
        for r in out.results
    }
    metadata = "feeds/rss_example/run_20261101-000000/metadata"
    assert seen == {
        ("ep-1", f"{metadata}/0001 - Episode 1.metadata.json", "Episode 1", "A show"),
        ("ep-2", f"{metadata}/0002 - Episode 2.metadata.json", "Episode 2", "A show"),
    }
