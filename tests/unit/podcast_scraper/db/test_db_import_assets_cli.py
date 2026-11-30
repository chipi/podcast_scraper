"""``podcast_scraper db import-assets``: the corpus's binaries to the assets root, one
transaction."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

import pytest
from sqlalchemy import create_engine, text

from podcast_scraper.db.cli_handlers import parse_db_argv, run_db_cli
from tests._corpus_rows import _empty_corpus_tables
from tests._database import worker_database_url

LOG = logging.getLogger(__name__)
ART = ".podcast_scraper/corpus-art/sha256/aa/bb/" + "a" * 64 + ".jpg"


@pytest.fixture(autouse=True)
def _database_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[str]:
    url = worker_database_url()
    if url is None:
        pytest.fail("set PODCAST_TEST_DATABASE_URL (make test-db-up)")
    monkeypatch.setenv("PODCAST_DATABASE_URL", url)
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(tmp_path / "assets"))
    engine = create_engine(url)
    # ROW15-SHIM: corpus_0027 (plan row 15) adds this column; drop the shim at the rebase onto it.
    shim = "ALTER TABLE corpus.assets ADD COLUMN IF NOT EXISTS attrs JSONB NOT NULL DEFAULT '{}'"
    try:
        with engine.begin() as conn:
            conn.execute(text(shim))
        yield url
        # The command commits; the worker's database is shared with every later test.
        with engine.begin() as conn:
            _empty_corpus_tables(conn)
            conn.execute(text("ALTER TABLE corpus.assets DROP COLUMN IF EXISTS attrs"))
    finally:
        engine.dispose()


def _corpus(root: Path) -> Path:
    meta = root / "metadata"
    meta.mkdir(parents=True)
    doc = {
        "feed": {"feed_id": "show", "title": "A show", "image_local_relpath": ART},
        "episode": {"episode_id": "a", "title": "First"},
    }
    (meta / "a.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    (root / ART).parent.mkdir(parents=True)
    (root / ART).write_bytes(b"art")
    assert run_db_cli(parse_db_argv(["import-corpus", "--root", str(root)]), LOG) == 0
    return root


def _assets(url: str) -> list[tuple[str, str]]:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            rows = conn.execute(text("SELECT owner_kind, path FROM corpus.assets")).all()
            return [(r.owner_kind, r.path) for r in rows]
    finally:
        engine.dispose()


def test_it_copies_registers_and_a_second_run_copies_nothing(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _corpus(tmp_path / "corpus")
    capsys.readouterr()
    assert run_db_cli(parse_db_argv(["import-assets", "--from", str(root)]), LOG) == 0
    out = capsys.readouterr().out
    assert "copied 1, present 0, rows 1, sources linked 1, merged 0, skipped 0, refused 0" in out
    assert _assets(_database_url) == [("source", "corpus-art" + ART.split("corpus-art", 1)[1])]
    assert (tmp_path / "assets" / "corpus-art").is_dir()
    assert run_db_cli(parse_db_argv(["import-assets", "--from", str(root)]), LOG) == 0
    assert "copied 0, present 1, rows 1" in capsys.readouterr().out


def test_a_refusal_writes_no_rows_and_exits_1(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _corpus(tmp_path / "corpus")
    images = root / "enrichments" / "person_images"
    images.mkdir(parents=True)
    (images / "nobody.png").write_bytes(b"x")
    (images / "nobody.image.json").write_text("[not an object]", encoding="utf-8")
    assert run_db_cli(parse_db_argv(["import-assets", "--from", str(root)]), LOG) == 1
    out = capsys.readouterr().out
    assert "REFUSED enrichments/person_images/nobody.png: nobody.image.json is not a JSON" in out
    assert _assets(_database_url) == []


def test_a_slug_with_no_entity_is_skipped_and_listed_not_refused(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _corpus(tmp_path / "corpus")
    images = root / "enrichments" / "person_images"
    images.mkdir(parents=True)
    (images / "nobody.png").write_bytes(b"x")
    assert run_db_cli(parse_db_argv(["import-assets", "--from", str(root)]), LOG) == 0
    out = capsys.readouterr().out
    assert "merged 0, skipped 1, refused 0" in out
    assert "SKIPPED enrichments/person_images/nobody.png: no entity person:nobody" in out
    assert [kind for kind, _ in _assets(_database_url)] == ["source"]


def test_a_dry_run_copies_and_writes_nothing(
    tmp_path: Path, _database_url: str, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _corpus(tmp_path / "corpus")
    capsys.readouterr()
    argv = ["import-assets", "--from", str(root), "--dry-run"]
    assert run_db_cli(parse_db_argv(argv), LOG) == 0
    assert "would copy 1, present 0, rows 1" in capsys.readouterr().out
    assert not (tmp_path / "assets").exists()
    assert _assets(_database_url) == []


def test_it_needs_the_assets_root_and_a_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run_db_cli(parse_db_argv(["import-assets", "--from", str(tmp_path / "no")]), LOG) == 1
    monkeypatch.delenv("PODCAST_ASSETS_ROOT")
    assert run_db_cli(parse_db_argv(["import-assets", "--from", str(tmp_path)]), LOG) == 1
