"""E2E: a written (non-podcast) type's part of the rows index build and its search.

Builds the real two-tier index from rows (the pipeline's entry point) over a corpus holding a
registered written type, reads the lance tables back, and searches them through
``written_index.search_written``, with the real embedding model from the local cache (no network).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import pytest
from sqlalchemy import update
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.e2e, pytest.mark.ml_models]

pytest.importorskip("lancedb")

from podcast_scraper import content_types as ct  # noqa: E402
from podcast_scraper.db.schema import content_items  # noqa: E402
from podcast_scraper.search import two_tier_indexer, written_index  # noqa: E402
from podcast_scraper.search.hybrid_search import lance_index_dir  # noqa: E402
from podcast_scraper.search.two_tier_rows import build_two_tier_index_from_rows  # noqa: E402
from tests.integration.search.test_written_index import (  # noqa: E402,F401
    _corpus,
    _filing,
    _installed,
    _kinds,
    _table,
    engine,
    FILINGS,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401

MODEL = two_tier_indexer.DEFAULT_MODEL


def _build(engine: Engine, root: Path, **spec: Any) -> dict[str, int]:  # noqa: F811
    with _installed(_filing(part=ct.written_index_part, **spec)):
        ids = _corpus(engine, root)
        build_two_tier_index_from_rows(root, lance_index_dir(root), engine=engine)
    return ids


def test_build_writes_the_types_passages_and_topics_and_search_finds_them(
    engine: Engine, tmp_path: Path  # noqa: F811
) -> None:
    _build(engine, tmp_path, searchable=True)
    lance = lance_index_dir(tmp_path)
    passages = _table(lance, written_index.TABLE)
    assert {r["item_id"] for r in passages} == {f"item:{FILINGS}:1", f"item:{FILINGS}:2"}
    assert {r["content_type"] for r in passages} == {FILINGS}
    assert not any("exhibit" in r["text"] for r in passages)
    topics = _table(lance, written_index.AUX_TABLE)
    assert {r["source_id"] for r in topics} == {"topic:rates", "topic:energy"}
    assert {k for k in _kinds(engine) if k[0] == written_index.TOPIC_KIND} == {
        (written_index.TOPIC_KIND, f"item:{FILINGS}:1#topic:rates"),
        (written_index.TOPIC_KIND, f"item:{FILINGS}:2#topic:energy"),
    }

    hits = written_index.search_written(lance, "Interest rates", MODEL, FILINGS)
    assert {i for i, _ in hits} == {f"item:{FILINGS}:1", f"item:{FILINGS}:2"}
    assert hits[0][0] == f"item:{FILINGS}:1"
    best = written_index.search_written(lance, "Energy prices", MODEL, FILINGS, top_k=1)
    assert [i for i, _ in best] == [f"item:{FILINGS}:2"]


def test_search_refuses_a_bad_day_and_finds_nothing_for_another_type_or_no_table(
    engine: Engine, tmp_path: Path  # noqa: F811
) -> None:
    _build(engine, tmp_path, searchable=True)
    lance = lance_index_dir(tmp_path)
    with pytest.raises(ValueError, match="since must be a day"):
        written_index.search_written(lance, "Interest", MODEL, FILINGS, since="yesterday")
    assert written_index.search_written(lance, "Interest", MODEL, "other_type") == []
    assert written_index.search_written(lance, "Interest", MODEL, FILINGS, since="2999-01-01") == []
    assert written_index.search_written(tmp_path / "no-index", "Interest", MODEL, FILINGS) == []


def test_a_type_that_is_not_searchable_keeps_topics_but_no_passages(
    engine: Engine, tmp_path: Path  # noqa: F811
) -> None:
    _build(engine, tmp_path, searchable=False)
    lance = lance_index_dir(tmp_path)
    assert _table(lance, written_index.TABLE) == []
    assert len(_table(lance, written_index.AUX_TABLE)) == 2


def test_a_rebuild_drops_the_rows_of_an_item_no_longer_served(
    engine: Engine, tmp_path: Path  # noqa: F811
) -> None:
    ids = _build(engine, tmp_path, searchable=True)
    with engine.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.item_id == ids[f"item:{FILINGS}:1"])
            .values(served=0, unusable=True)
        )
    with _installed(_filing(part=ct.written_index_part, searchable=True)):
        build_two_tier_index_from_rows(tmp_path, lance_index_dir(tmp_path), engine=engine)
    lance = lance_index_dir(tmp_path)
    left: List[str] = [r["item_id"] for r in _table(lance, written_index.TABLE)]
    assert left and set(left) == {f"item:{FILINGS}:2"}
    assert {r["episode_id"] for r in _table(lance, written_index.AUX_TABLE)} == {
        f"item:{FILINGS}:2"
    }
    hits = written_index.search_written(lance, "Interest rates", MODEL, FILINGS)
    assert [i for i, _ in hits] == [f"item:{FILINGS}:2"]
