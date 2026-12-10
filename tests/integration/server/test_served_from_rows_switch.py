"""With ``PODCAST_CORPUS_SERVED_FROM_ROWS`` on, the API serves a corpus whose directory is absent.

The switch is ``db.settings.corpus_served_from_rows``. This file covers what stands before any
reader: the boot, the ``path=`` gate and the cache token. Off, all three behave as before.
"""

from __future__ import annotations

import logging
import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper import perf_cache  # noqa: E402
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS  # noqa: E402
from podcast_scraper.server import catalog_cache, cli_handlers  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.pathutil import (  # noqa: E402
    CorpusPathRequestError,
    resolve_corpus_path_param,
)
from tests.integration.conftest import APP_VALIDATION_CORPUS  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.app]


@pytest.fixture()
def missing(tmp_path: Path) -> Path:
    return tmp_path / "no-corpus-here"


def test_off_a_missing_corpus_dir_is_still_refused_at_the_gate_and_the_boot(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    with pytest.raises(CorpusPathRequestError, match="Not a directory"):
        resolve_corpus_path_param(str(missing), missing)
    monkeypatch.setitem(sys.modules, "uvicorn", MagicMock())
    assert cli_handlers.run_serve(Namespace(output_dir=str(missing)), logging.getLogger("t")) == 2


def test_on_the_boot_starts_without_the_corpus_dir(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    started = MagicMock()
    monkeypatch.setitem(sys.modules, "uvicorn", started)
    args = Namespace(output_dir=str(missing), host="127.0.0.1", port=8000, reload=False)
    args.no_static = True
    assert cli_handlers.run_serve(args, logging.getLogger("t")) == 0
    assert started.run.called


def test_on_a_file_where_the_corpus_dir_should_be_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    not_a_dir = tmp_path / "corpus"
    not_a_dir.write_text("", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "uvicorn", MagicMock())
    assert cli_handlers.run_serve(Namespace(output_dir=str(not_a_dir)), logging.getLogger("t")) == 2


def test_on_the_gate_takes_the_root_but_not_a_path_outside_it(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    assert resolve_corpus_path_param(str(missing), missing) == missing.resolve()
    with pytest.raises(CorpusPathRequestError, match="configured corpus root"):
        resolve_corpus_path_param(str(missing.parent), missing)


def test_on_the_catalog_is_served_with_the_corpus_dir_absent(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows hold the app-validation corpus; the server is pointed at a directory that does not
    exist and serves that corpus's episodes for ``path=`` the root, as the viewer sends it."""
    from tests._corpus_rows import corpus_rows_settled

    expected = len(catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN))
    assert expected > 0
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False))
    with corpus_rows_settled():
        r = client.get("/api/corpus/episodes", params={"path": str(missing), "limit": 1000})
    assert r.status_code == 200, r.text
    assert len(r.json()["items"]) == expected
    assert not missing.exists()


def test_on_the_app_starts_and_stops_with_the_corpus_dir_absent_and_serves_ops_usage(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lifespan runs (startup and shutdown), with the operator APIs on as a deployment has
    them, and creates no corpus directory: the file job registry's startup reconcile wrote
    ``.viewer/jobs.jsonl`` before the registry became the ``corpus.jobs`` table (#2701)."""
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setenv("APP_DATA_DIR", str(missing.parent / "app-data"))
    app = create_app(
        missing,
        static_dir=False,
        enable_feeds_api=True,
        enable_operator_config_api=True,
        enable_jobs_api=True,
    )
    with corpus_rows_settled(), TestClient(app, raise_server_exceptions=False) as client:
        usage = client.get("/api/ops/corpus/usage")
        episodes = client.get("/api/corpus/episodes", params={"path": str(missing)})
    assert usage.status_code == 200, usage.text
    assert usage.json()["source"] == "rows"
    assert episodes.status_code == 200, episodes.text
    assert not missing.exists()


def test_on_ops_usage_is_the_corpus_tables_with_the_corpus_dir_absent(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``/ops/corpus/usage`` walked the directory: absent, it raised (a 500), then said 0 bytes.
    Served from rows it is each corpus table's size, indexes included, largest first."""
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False), raise_server_exceptions=False)
    with corpus_rows_settled():
        r = client.get("/api/ops/corpus/usage")
    assert not missing.exists()
    assert r.status_code == 200, r.text
    body = r.json()
    tables = {d["path"]: d["bytes"] for d in body["by_directory"]}
    assert body["source"] == "rows"
    assert tables["content_items"] > 0 and tables["segments"] > 0
    assert body["total_bytes"] == sum(tables.values())
    assert [d["bytes"] for d in body["by_directory"]] == sorted(tables.values(), reverse=True)


def test_off_the_cache_token_is_still_the_corpus_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    (tmp_path / "corpus_run_summary.json").write_text("{}", encoding="utf-8")
    os.utime(tmp_path / "corpus_run_summary.json", (1_000_000, 1_000_000))
    assert perf_cache.corpus_mtime(tmp_path) == 1_000_000


def test_on_the_news_token_still_moves_with_a_news_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The corpus token is a hash up to 2**52 served from rows: combined by ``max`` with folder
    times (about 1.7e9) it always won, and a news item's rights changing never showed."""
    import os
    import time

    from podcast_scraper.server import news_access

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(perf_cache, "corpus_mtime", lambda _root: float(2**51))
    meta = tmp_path / "sources" / "news_article" / "pub" / "run_1" / "metadata"
    meta.mkdir(parents=True)
    # Later than the publisher registry file's own time, which is a stamp too.
    later = time.time() + 1000
    os.utime(meta, (later, later))
    before = news_access._news_token(tmp_path)
    os.utime(meta, (later + 1000, later + 1000))
    assert news_access._news_token(tmp_path) != before


def test_on_the_cache_token_is_the_rows_and_a_revision_bump_moves_it(
    missing: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row migration reaches the caches keyed on ``corpus_mtime`` through
    ``bump_corpus_revision``, as 0055's seed does; a file stamp would never move here. The next
    ``fresh()`` block sees it; the block that read the token before the bump keeps that token
    (database's review R3: one token read per outermost block)."""
    from podcast_scraper.db import rw_engine
    from podcast_scraper.upgrade.rows import bump_corpus_revision
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        with perf_cache.fresh():
            before = perf_cache.corpus_mtime(missing)
            assert before == catalog_cache.catalog_token()
            with rw_engine().begin() as conn:
                assert bump_corpus_revision(conn)
            assert perf_cache.corpus_mtime(missing) == before
        with perf_cache.fresh():
            assert perf_cache.corpus_mtime(missing) != before


@pytest.mark.parametrize("audit", ["integrity", "preprocessing"])
def test_on_the_files_only_ops_audits_say_unavailable_with_the_corpus_dir_absent(
    missing: Path, monkeypatch: pytest.MonkeyPatch, audit: str
) -> None:
    """Both audits walk the corpus files; served from rows they answer UNAVAILABLE with
    ``"source": "rows"``, never a verdict over a directory that is not the corpus (database,
    2026-11-30)."""
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False), raise_server_exceptions=False)
    r = client.get(f"/api/ops/corpus/{audit}")
    assert not missing.exists()
    assert r.status_code == 200, r.text
    assert {k: r.json()[k] for k in ("verdict", "source")} == {
        "verdict": "UNAVAILABLE",
        "source": "rows",
    }
