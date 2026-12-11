"""The one-time move of the ranking config from Player's row to the corpus file (batch 3,
``scripts/tools/move_ranking_config.py``): it writes what the row holds, as Player's Discover
reads it back; refuses to overwrite a file the control plane may have written; writes nothing on a
dry run or with no row."""

from __future__ import annotations

import importlib.util
import json
import os
import uuid
from pathlib import Path
from types import ModuleType
from typing import Iterator

import pytest
from sqlalchemy import create_engine, text

from podcast_scraper import ranking_config as rc

pytestmark = [pytest.mark.integration]

ROW = {"signals": [{"name": "trend_velocity", "enabled": True, "weight": 2.5, "params": {}}]}


def _script() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts" / "tools" / "move_ranking_config.py"
    spec = importlib.util.spec_from_file_location("move_ranking_config", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def player_schema() -> Iterator[tuple[str, str]]:
    url = os.environ.get("PODCAST_TEST_DATABASE_URL")
    if not url:
        pytest.skip("PODCAST_TEST_DATABASE_URL is not set")
    schema = f"move_rc_{uuid.uuid4().hex[:8]}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
        conn.execute(
            text(f"CREATE TABLE {schema}.player_ranking_config (id int PRIMARY KEY, config jsonb)")
        )
    try:
        yield url, schema
    finally:
        with engine.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        engine.dispose()


def _put_row(url: str, schema: str) -> None:
    engine = create_engine(url)
    with engine.begin() as conn:
        insert = f"INSERT INTO {schema}.player_ranking_config VALUES (1, CAST(:c AS jsonb))"  # nosec B608
        conn.execute(text(insert), {"c": json.dumps(ROW)})
    engine.dispose()


def _args(url: str, schema: str, root: Path, *extra: str) -> list[str]:
    return ["--database-url", url, "--schema", schema, "--corpus-root", str(root), *extra]


def test_the_row_becomes_the_file_discover_reads(player_schema, tmp_path: Path) -> None:
    url, schema = player_schema
    _put_row(url, schema)
    assert _script().main(_args(url, schema, tmp_path)) == 0
    assert rc.load_ranking_config(tmp_path) == rc.ranking_config_from_dict(ROW)


def test_an_existing_file_is_not_overwritten_unless_asked(player_schema, tmp_path: Path) -> None:
    url, schema = player_schema
    _put_row(url, schema)
    target = rc.ranking_config_path(tmp_path)
    target.write_text('{"signals": []}', encoding="utf-8")
    assert _script().main(_args(url, schema, tmp_path)) == 2
    assert target.read_text(encoding="utf-8") == '{"signals": []}'
    assert _script().main(_args(url, schema, tmp_path, "--replace")) == 0
    assert rc.load_ranking_config(tmp_path) == rc.ranking_config_from_dict(ROW)


def test_a_dry_run_and_an_empty_table_write_nothing(player_schema, tmp_path: Path) -> None:
    url, schema = player_schema
    assert _script().main(_args(url, schema, tmp_path)) == 0
    assert not rc.ranking_config_path(tmp_path).exists()
    _put_row(url, schema)
    assert _script().main(_args(url, schema, tmp_path, "--dry-run")) == 0
    assert not rc.ranking_config_path(tmp_path).exists()
