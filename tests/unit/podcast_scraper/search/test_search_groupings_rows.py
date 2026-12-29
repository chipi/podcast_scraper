"""Search's theme and storyline joins served from rows (plan row 22, the Search family): a
``kg_topic`` hit takes its theme and a ``storyline`` hit its storyline from the published cluster
build (``intents.clusters_of_kind``), with the corpus dir empty, and the extension's file readers
are not asked. As from files, only while an extension provides groupings: with none installed a
hit carries no grouping field and a storyline hit is dropped."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper import perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.search import corpus_search, groupings, groupings_rows, groupings_served
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY
from tests.unit.podcast_scraper.db.test_db_import_enrich import (
    _corpus,
    _groupings,
    _ITEM,
    _second_episode,
)

#: An extension that provides groupings: the rows are read only while one is installed.
_GROUPINGS = Extension(name="groupings-provider", groupings=groupings.TopicGroupings())


def _row(doc_type: str, source_id: str) -> Dict[str, Any]:
    return {"id": source_id, "metadata": {"doc_type": doc_type, "source_id": source_id}}


def _refuse(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("served from rows, the extension's file reader was asked")


@pytest.fixture
def served(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> Iterator[Path]:
    _corpus(tmp_path)
    _second_episode(tmp_path)
    _groupings(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="public")
    shutil.rmtree(tmp_path)
    tmp_path.mkdir()

    @contextmanager
    def hold(_engine: Any) -> Iterator[Connection]:
        yield conn

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", hold)
    from podcast_scraper.server import catalog_cache

    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: "token")
    for name in (
        "load_theme_enrichment_map",
        "top_storylines_by_member_count",
        "storyline_episode_ids",
    ):
        monkeypatch.setattr(corpus_search, name, _refuse)
    perf_cache.clear()
    with use_extensions([_GROUPINGS]):
        yield tmp_path
    perf_cache.clear()
    conn.rollback()


def test_a_topic_hit_takes_its_theme_from_rows_with_the_corpus_dir_empty(served: Path) -> None:
    rows: List[Dict[str, Any]] = [
        _row("kg_topic", "topic:ml"),
        _row("kg_topic", "topic:elsewhere"),
        _row("insight", "topic:ai"),
    ]
    corpus_search._attach_topic_cluster_metadata(rows, served)
    assert list(served.iterdir()) == []
    assert rows[0]["metadata"]["topic_cluster"] == {
        "graph_compound_parent_id": "tc:ai",
        "canonical_label": "ai",
        "cil_alias_target_topic_id": "topic:ai",
    }
    assert "topic_cluster" not in rows[1]["metadata"]
    assert "topic_cluster" not in rows[2]["metadata"]


def test_a_storyline_hit_takes_its_storyline_from_rows_and_an_orphan_is_dropped(
    served: Path,
) -> None:
    rows = [
        _row("insight", "i1"),
        _row("storyline", "thc:gone"),
        _row("storyline", "thc:machines"),
    ]
    out = corpus_search._attach_storyline_metadata(rows, served)
    assert [r["id"] for r in out] == ["i1", "thc:machines"]
    assert out[1]["metadata"] == {
        "doc_type": "storyline",
        "source_id": "thc:machines",
        "storyline_label": "machines",
        "storyline_size": 2,
        "anchor_topic_id": "topic:ai",
        "storyline_episode_ids": [_ITEM],
    }


def test_a_storyline_with_no_marked_anchor_opens_at_its_highest_lift_member() -> None:
    members = [
        {"topic_id": "topic:b", "lift_to_cluster": 2.0},
        {"topic_id": "topic:a", "lift_to_cluster": 2.0},
        {"topic_id": "topic:c", "lift_to_cluster": None},
    ]
    assert groupings_rows.storyline_anchor({"anchor": None, "members": members}) == "topic:a"
    assert groupings_rows.storyline_anchor({"anchor": "topic:c", "members": members}) == "topic:c"
    assert groupings_rows.storyline_anchor({"anchor": None, "members": []}) is None


def test_search_and_the_served_groupings_read_the_clusters_once(
    served: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Search's groupings take ``groupings_served``'s cached clusters: a cold request that needs
    both reads each kind once, not once for each (database's review R2.3)."""
    from podcast_scraper.db import intents
    from podcast_scraper.search import groupings_served

    calls: List[str] = []
    real = intents.clusters_of_kind

    def counting(conn: Connection, kind: str, **kw: Any) -> List[Dict[str, Any]]:  # noqa: F811
        calls.append(kind)
        return real(conn, kind, **kw)

    monkeypatch.setattr(intents, "clusters_of_kind", counting)
    corpus_search._served_groupings(served)
    groupings_served._clusters()
    corpus_search._served_groupings(served)
    assert sorted(calls) == ["storyline", "theme"]


def test_with_no_groupings_extension_rows_give_no_grouping(served: Path) -> None:
    """Common's test_groupings_extension case on rows: ``use_extensions([])`` strips a hit's
    ``topic_cluster`` and drops a storyline hit, though the published build has both, and a value
    read while the extension was installed is not served after."""
    corpus_search._attach_topic_cluster_metadata([_row("kg_topic", "topic:ml")], served)
    with use_extensions([]):
        rows = [_row("kg_topic", "topic:ml"), _row("storyline", "thc:machines")]
        corpus_search._attach_topic_cluster_metadata(rows, served)
        kept = corpus_search._attach_storyline_metadata(rows, served)
        assert "topic_cluster" not in rows[0]["metadata"]
        assert [r["metadata"]["doc_type"] for r in kept] == ["kg_topic"]
        assert groupings_served.theme_map_by_topic(served) == {}
        assert groupings_served.storyline_map_by_topic(served) == {}
    rows = [_row("kg_topic", "topic:ml")]
    corpus_search._attach_topic_cluster_metadata(rows, served)
    assert rows[0]["metadata"]["topic_cluster"]["graph_compound_parent_id"] == "tc:ai"
