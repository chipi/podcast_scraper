"""The rows harness (``tests._corpus_rows``) imports the corpus a test serves before a rows read
that is not a catalog read, and drops every cache between tests; it counts the index writer's temp
file as a runtime output, as it counts the sidecar it becomes."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from podcast_scraper import perf_cache
from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from tests._corpus_rows import _files, write_episode
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

_OTHER_CORPUS = Path(__file__).resolve().parents[2] / "fixtures" / "viewer-validation-corpus" / "v3"


def _item_count() -> int:
    with read_connection(corpus_ro_engine()) as conn:
        return int(conn.execute(select(func.count()).select_from(content_items)).scalar_one())


def test_a_request_whose_first_read_is_a_direct_rows_read_reads_its_own_corpus() -> None:
    """No catalog read and no token read in the request: the read itself imports the corpus of the
    app serving it (Player's ``carried_by``, ``umbrella_tokens``, ``top_themes_by_member_count``).
    One test, so that xdist cannot run the reads on different workers."""
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    first = _item_count()

    app = create_app(output_dir=_OTHER_CORPUS)

    def probe(request: Request) -> dict:
        return {"items": _item_count()}

    app.add_api_route("/__probe", probe)
    with TestClient(app) as client:
        seen = client.get("/__probe").json()["items"]

    catalog_cache.cached_catalog(_OTHER_CORPUS, viewer=Viewer.ADMIN)
    own = _item_count()
    assert first != own, (first, own)
    assert seen == own, (seen, first, own)


def test_a_direct_read_over_a_corpus_the_test_wrote_imports_it(tmp_path: Path) -> None:
    write_episode(tmp_path, "feeds/f/run_1/metadata/ep", episode_id="ep")
    app = create_app(output_dir=tmp_path)

    def probe(request: Request) -> dict:
        return {"items": _item_count()}

    app.add_api_route("/__probe", probe)
    with TestClient(app) as client:
        assert client.get("/__probe").json()["items"] == 1


_LEFT_BEHIND = "harness_direct_reads_namespace"


def test_a_cache_entry_is_left_behind() -> None:
    """Paired with the next test, which runs after it in one process: a namespace no list names."""
    perf_cache.get_or_compute(_LEFT_BEHIND, "key", 1.0, lambda: "from the former test")


def test_no_cache_entry_outlives_its_test() -> None:
    assert perf_cache.get_or_compute(_LEFT_BEHIND, "key", 1.0, lambda: "fresh") == "fresh"


def test_the_index_writers_temp_file_is_a_runtime_output(tmp_path: Path) -> None:
    """``two_tier_indexer`` writes ``search/.metadata.json.<random>.tmp`` and renames it to the
    sidecar the harness already leaves out: written into a fixture corpus it failed the session."""
    (tmp_path / "search").mkdir()
    (tmp_path / "search" / ".metadata.json.k3j2h1.tmp").write_text("{}", encoding="utf-8")
    (tmp_path / "search" / "metadata.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("kept", encoding="utf-8")
    assert sorted(_files(tmp_path)) == ["notes.txt"]


def test_the_tables_are_emptied_only_after_a_started_apps_search_warmup_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An app's lifespan starts ``search-warmup`` on a daemon thread that nothing joins, and its
    search reads rows (importing the corpus it serves through the harness): still writing when the
    teardown's TRUNCATE ran, it deadlocked with it on the worker database (full run, 2026-12-30)."""
    import threading
    import time

    from podcast_scraper.search import hybrid_search
    from tests._database import empty_kernel_tables

    finished = threading.Event()

    def slow_search(*_args: object, **_kwargs: object) -> list:
        time.sleep(0.5)
        finished.set()
        return []

    monkeypatch.setattr(hybrid_search, "hybrid_candidates", slow_search)
    monkeypatch.delenv("PODCAST_SERVE_WARM_SEARCH", raising=False)
    with TestClient(create_app(output_dir=tmp_path)):
        pass
    assert not finished.is_set()
    empty_kernel_tables()
    assert finished.is_set()
