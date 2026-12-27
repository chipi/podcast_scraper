"""``index --reindex-items FILE``: rung 3's command. It forgets the named items' fingerprints for
the configured model, then runs the same incremental index as a bare ``index``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import patch

import pytest

from podcast_scraper.search import cli_handlers

pytestmark = pytest.mark.unit

_STATS = SimpleNamespace(
    errors=[],
    episodes_scanned=2,
    episodes_skipped_unchanged=1,
    episodes_reindexed=1,
    vectors_upserted=0,
)


def _args(tmp_path: Path, items: Path, **kw: Any) -> argparse.Namespace:
    ns = cli_handlers.parse_index_argv(
        ["--output-dir", str(tmp_path), "--reindex-items", str(items)]
    )
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def _items(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "items.txt"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_named_items_are_forgotten_for_the_configured_model_before_the_index_runs(
    tmp_path: Path,
) -> None:
    calls: List[Any] = []

    def forget(engine: Any, names: set, model_id: str) -> int:
        calls.append(("forget", engine, names, model_id))
        return len(names)

    def index(*a: Any, **k: Any) -> SimpleNamespace:
        calls.append("index")
        return _STATS

    with (
        patch.object(cli_handlers, "_pipeline_engine", return_value="engine"),
        patch("podcast_scraper.search.two_tier_rows.forget_item_fingerprints", side_effect=forget),
        patch.object(cli_handlers, "index_corpus", side_effect=index),
    ):
        args = _args(tmp_path, _items(tmp_path, "ep-1\n\nep-2\n"))
        code = cli_handlers.run_index_cli(args, logging.getLogger("t"))
    assert code == cli_handlers.EXIT_SUCCESS
    first, second = calls
    assert first[:3] == ("forget", "engine", {"ep-1", "ep-2"}) and isinstance(first[3], str)
    assert first[3]
    assert second == "index"


@pytest.mark.parametrize("flag", ["rebuild", "stats"])
def test_it_is_refused_with_rebuild_or_stats_and_nothing_is_forgotten(
    tmp_path: Path, flag: str
) -> None:
    with (
        patch("podcast_scraper.search.two_tier_rows.forget_item_fingerprints") as forget,
        patch.object(cli_handlers, "index_corpus") as index,
    ):
        args = _args(tmp_path, _items(tmp_path, "ep-1\n"), **{flag: True})
        code = cli_handlers.run_index_cli(args, logging.getLogger("t"))
    assert code == cli_handlers.EXIT_INVALID_ARGS
    forget.assert_not_called()
    index.assert_not_called()


def test_an_empty_list_is_refused(tmp_path: Path) -> None:
    with patch.object(cli_handlers, "index_corpus") as index:
        code = cli_handlers.run_index_cli(
            _args(tmp_path, _items(tmp_path, "\n")), logging.getLogger("t")
        )
    assert code == cli_handlers.EXIT_INVALID_ARGS
    index.assert_not_called()


def test_a_name_that_is_no_item_stops_before_the_index(tmp_path: Path) -> None:
    with (
        patch.object(cli_handlers, "_pipeline_engine", return_value="engine"),
        patch(
            "podcast_scraper.search.two_tier_rows.forget_item_fingerprints",
            side_effect=ValueError("not an item: ep-9"),
        ),
        patch.object(cli_handlers, "index_corpus") as index,
    ):
        code = cli_handlers.run_index_cli(
            _args(tmp_path, _items(tmp_path, "ep-9\n")), logging.getLogger("t")
        )
    assert code == cli_handlers.EXIT_INVALID_ARGS
    index.assert_not_called()
