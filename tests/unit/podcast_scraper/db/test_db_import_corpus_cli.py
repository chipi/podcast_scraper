"""``podcast_scraper db import-corpus``: a file corpus into the corpus schema, one transaction."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from sqlalchemy import create_engine, func, select

from podcast_scraper.db.cli_handlers import parse_db_argv, run_db_cli
from podcast_scraper.db.schema import content_items, search_chunks
from tests._corpus_rows import _empty_corpus_tables
from tests._database import worker_database_url

LOG = logging.getLogger(__name__)


@pytest.fixture(autouse=True)
def _database_url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    url = worker_database_url()
    if url is None:
        pytest.fail("set PODCAST_TEST_DATABASE_URL (make test-db-up)")
    monkeypatch.setenv("PODCAST_DATABASE_URL", url)
    yield url
    # The command commits; the worker's database is shared with every later test.
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            _empty_corpus_tables(conn)
    finally:
        engine.dispose()


def _corpus(root: Path) -> Path:
    meta = root / "metadata"
    meta.mkdir(parents=True)
    for stem, title in (("a", "First"), ("b", None)):
        feed = {"feed_id": "show", "title": "A show"} if title else {"feed_id": "show"}
        doc = {
            "feed": feed,
            "episode": {"episode_id": stem, "title": title or "Second"},
        }
        (meta / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    (meta / "c.metadata.json").write_text(
        json.dumps({"feed": {"feed_id": "untitled"}, "episode": {"episode_id": "c", "title": "C"}}),
        encoding="utf-8",
    )
    return root


def _items(url: str) -> int:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return int(conn.execute(select(func.count()).select_from(content_items)).scalar_one())
    finally:
        engine.dispose()


def test_it_writes_the_corpus_and_prints_what_it_refused(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _items(_database_url)
    code = run_db_cli(parse_db_argv(["import-corpus", "--root", str(_corpus(tmp_path))]), LOG)
    out = capsys.readouterr().out
    assert code == 0
    assert "wrote sources 1, items 2," in out
    assert "refused: 1" in out and "REFUSED metadata/c.metadata.json" in out
    assert _items(_database_url) == before + 2


def test_it_prints_each_skipped_sidecar_on_its_own_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _corpus(tmp_path)
    (root / "metadata" / "a.context.json").write_text("[not json", encoding="utf-8")
    assert run_db_cli(parse_db_argv(["import-corpus", "--root", str(root)]), LOG) == 0
    out = capsys.readouterr().out
    assert "skipped: 1" in out and "SKIPPED metadata/a.metadata.json: context sidecar" in out
    assert "skipped [(" not in out


def test_a_dry_run_writes_nothing(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _items(_database_url)
    args = parse_db_argv(["import-corpus", "--root", str(_corpus(tmp_path)), "--dry-run"])
    assert run_db_cli(args, LOG) == 0
    assert "would write sources 1, items 2," in capsys.readouterr().out
    assert _items(_database_url) == before


def _hooked(monkeypatch: pytest.MonkeyPatch, hook: Callable[[Any, Path], None]) -> None:
    from podcast_scraper import stage_hooks

    hooks = stage_hooks.PipelineHooks(name="test-gi", corpus_rows_imported=(hook,))
    real = stage_hooks._all
    monkeypatch.setattr(stage_hooks, "_all", lambda: iter([*real(), hooks]))


def test_the_corpus_rows_hooks_write_in_the_import_after_its_items_and_only_with_derived(
    tmp_path: Path, _database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Common's identity and GI rows (``corpus_rows_imported``) name the items, and the groupings
    name them: they are written between the two, in the import's transaction. ``--no-derived``
    (the cut-over) runs Common's imports itself, so the hooks do not run there."""
    seen: list[tuple[int, Path, bool]] = []

    def _hook(conn: Any, root: Path) -> None:
        items = conn.execute(select(func.count()).select_from(content_items)).scalar_one()
        seen.append((int(items), root, conn.in_transaction()))

    _hooked(monkeypatch, _hook)
    root = _corpus(tmp_path)
    assert (
        run_db_cli(parse_db_argv(["import-corpus", "--root", str(root), "--no-derived"]), LOG) == 0
    )
    assert seen == []
    engine = create_engine(_database_url)
    try:
        with engine.begin() as conn:
            _empty_corpus_tables(conn)
    finally:
        engine.dispose()
    assert run_db_cli(parse_db_argv(["import-corpus", "--root", str(root)]), LOG) == 0
    assert seen == [(2, root.resolve(), True)]


def test_a_hook_that_raises_rolls_the_whole_import_back(
    tmp_path: Path, _database_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _refuse(conn: Any, root: Path) -> None:
        raise RuntimeError("a GI file does not parse")

    _hooked(monkeypatch, _refuse)
    before = _items(_database_url)
    args = parse_db_argv(["import-corpus", "--root", str(_corpus(tmp_path))])
    assert run_db_cli(args, LOG) != 0
    assert _items(_database_url) == before


def test_it_is_refused_while_another_holder_has_the_corpus_lease_and_releases_its_own(
    tmp_path: Path, _database_url: str
) -> None:
    from podcast_scraper.db import leases
    from podcast_scraper.db.schema import job_leases

    engine = create_engine(_database_url)
    try:
        leases.acquire(engine, [leases.LeaseRequest(leases.CORPUS, leases.SHARED)], "enricher:1")
        before = _items(_database_url)
        args = parse_db_argv(["import-corpus", "--root", str(_corpus(tmp_path))])
        assert run_db_cli(args, LOG) == 1
        assert _items(_database_url) == before
        leases.release(engine, "enricher:1")
        assert run_db_cli(args, LOG) == 0
        with engine.connect() as conn:
            assert conn.execute(select(func.count()).select_from(job_leases)).scalar_one() == 0
    finally:
        leases.release(engine, "enricher:1")
        engine.dispose()


def test_a_missing_root_is_an_error(tmp_path: Path) -> None:
    assert run_db_cli(parse_db_argv(["import-corpus", "--root", str(tmp_path / "no")]), LOG) == 1


def _chunks(url: str) -> int:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return int(conn.execute(select(func.count()).select_from(search_chunks)).scalar_one())
    finally:
        engine.dispose()


def test_it_writes_the_search_chunks_and_a_dry_run_leaves_none(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.podcast_scraper.db.test_search_chunks_writer import _episode

    _episode(tmp_path)
    before = _chunks(_database_url)
    args = parse_db_argv(["import-corpus", "--root", str(tmp_path), "--dry-run"])
    assert run_db_cli(args, LOG) == 0
    assert "search chunks: written 1" in capsys.readouterr().out
    assert _chunks(_database_url) == before
    assert run_db_cli(parse_db_argv(["import-corpus", "--root", str(tmp_path)]), LOG) == 0
    assert "search chunks: written 1" in capsys.readouterr().out
    assert _chunks(_database_url) > before


def test_no_derived_writes_no_groupings_and_build_projections_publishes_one_build(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    from podcast_scraper.db.schema import cluster_builds, projection_builds

    args = parse_db_argv(["import-corpus", "--root", str(_corpus(tmp_path)), "--no-derived"])
    assert run_db_cli(args, LOG) == 0
    assert "groups 0, group_members 0" in capsys.readouterr().out
    engine = create_engine(_database_url)
    try:
        with engine.connect() as conn:
            assert conn.execute(select(func.count()).select_from(cluster_builds)).scalar_one() == 0
        assert run_db_cli(parse_db_argv(["build-projections", "--dry-run"]), LOG) == 0
        assert "projections: would publish build" in capsys.readouterr().out
        with engine.connect() as conn:
            count = select(func.count()).select_from(projection_builds)
            assert conn.execute(count).scalar_one() == 0
        assert run_db_cli(parse_db_argv(["build-projections"]), LOG) == 0
        assert "projections: published build" in capsys.readouterr().out
        with engine.connect() as conn:
            states = conn.execute(select(projection_builds.c.state)).scalars().all()
        assert states == ["published"]
    finally:
        engine.dispose()
