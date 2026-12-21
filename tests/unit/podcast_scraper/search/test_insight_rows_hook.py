"""The rows build's refusal when the corpus has GI rows and no stage makes their index rows."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper import builtin_stage_hooks, stage_hooks
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items
from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.search import two_tier_rows
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.search.test_rows_source import (
    _add_insight,
    _full_doc,
    _REGISTRY,
    _transcript,
    _write,
)

pytestmark = pytest.mark.unit


def _no_rows(db: Any, item_id: int, **kw: Any) -> list:
    return []


@contextmanager
def _hooks(*hooks: Any) -> Iterator[None]:
    owner = Extension(
        name="gi", pipeline_hooks=stage_hooks.PipelineHooks(name="gi", index_rows_from_rows=hooks)
    )
    with (
        patch.object(builtin_stage_hooks, "BUILTIN", stage_hooks.PipelineHooks(name="b")),
        use_extensions([owner] if hooks else []),
    ):
        yield


def _corpus(db: Connection, root: Path, *, insight: bool) -> None:
    _write(root, "0001 - One", _full_doc(), body=_transcript())
    import_corpus(db, root, registry=_REGISTRY, unlisted="review")
    if insight:
        item_id = int(db.execute(select(content_items.c.item_id)).scalar_one())
        _add_insight(db, item_id, "insight:a", 0.5)


class _Engine:
    """The build's engine, over the test's own open transaction."""

    def __init__(self, db: Connection) -> None:
        self.db = db

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        yield self.db


def test_gi_rows_and_no_stage_for_them_is_refused_naming_the_hook(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(conn, tmp_path, insight=True)
    with _hooks():
        assert not stage_hooks.provides_index_rows_from_rows()
        why = two_tier_rows.missing_insight_rows_hook(conn)
        assert why is not None and "index_rows_from_rows" in why
        with pytest.raises(two_tier_rows.MissingInsightRowsHook, match="index_rows_from_rows"):
            two_tier_rows._require_insight_rows_hook(_Engine(conn))  # type: ignore[arg-type]
    conn.rollback()


def test_gi_rows_with_a_stage_for_them_are_not_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(conn, tmp_path, insight=True)
    with _hooks(_no_rows):
        assert stage_hooks.provides_index_rows_from_rows()
        assert two_tier_rows.missing_insight_rows_hook(conn) is None
        two_tier_rows._require_insight_rows_hook(_Engine(conn))  # type: ignore[arg-type]
    conn.rollback()


def test_a_corpus_with_no_gi_rows_needs_no_stage(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(conn, tmp_path, insight=False)
    with _hooks():
        assert two_tier_rows.missing_insight_rows_hook(conn) is None
    conn.rollback()
