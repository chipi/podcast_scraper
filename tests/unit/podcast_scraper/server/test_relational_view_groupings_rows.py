"""The relational view's themes and storylines served from rows (plan row 22, item 1): the interest
search, the label resolvers, a grouping's members and the storyline card read the published
cluster build, with the corpus dir empty and the groupings seam's file readers set to raise."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper import perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.search import groupings
from podcast_scraper.server import relational_view
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY
from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus, _groupings, _second_episode

_SEAM_READERS = (
    "theme_map_by_topic",
    "theme_siblings_by_topic",
    "top_themes_by_member_count",
    "storyline_map_by_topic",
    "storyline_siblings_by_topic",
    "top_storylines_by_member_count",
    "storyline_member_lift",
    "storyline_lifecycle",
    "storyline_anchors",
)


def _refuse(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("served from rows, the groupings seam's file reader was asked")


@pytest.fixture(autouse=True)
def _groupings_installed() -> Iterator[None]:
    """Rows give themes and storylines only while an installed extension provides groupings."""
    from podcast_scraper.extensions import Extension, use_extensions
    from podcast_scraper.search.groupings import TopicGroupings

    with use_extensions([Extension(name="groupings-provider", groupings=TopicGroupings())]):
        yield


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
    for name in _SEAM_READERS:
        monkeypatch.setattr(groupings, name, _refuse)
    perf_cache.clear()
    relational_view._theme_ref_by_norm_at.cache_clear()
    relational_view._storyline_ref_by_norm_at.cache_clear()
    yield tmp_path
    perf_cache.clear()
    relational_view._theme_ref_by_norm_at.cache_clear()
    relational_view._storyline_ref_by_norm_at.cache_clear()
    conn.rollback()


def test_the_interest_search_finds_a_theme_and_a_storyline_from_rows(served: Path) -> None:
    themes = relational_view.search_interests(served, "theme", "ai")
    assert [(h.id, h.label) for h in themes] == [("tc:ai", "ai")]
    storylines = relational_view.search_interests(served, "storyline", "mach")
    assert [(h.id, h.label, h.anchor_topic_id) for h in storylines] == [
        ("thc:machines", "machines", "topic:ai")
    ]
    assert list(served.iterdir()) == []


def test_a_label_and_an_earlier_name_resolve_from_rows(served: Path) -> None:
    theme = relational_view._theme_ref_by_norm(served)["ai"]
    assert (theme.id, theme.kind) == ("tc:ai", "theme")
    storylines = relational_view._storyline_ref_by_norm(served)
    assert (storylines["machines"].id, storylines["machines"].kind) == ("topic:ai", "storyline")
    assert storylines["thinking machines"].label == "machines"


def test_a_groupings_members_come_from_rows(served: Path) -> None:
    assert relational_view._cluster_member_topic_ids(served, "tc:ai", "theme") == (
        "ai",
        ["topic:ai", "topic:ml"],
    )
    assert relational_view._cluster_member_topic_ids(served, "topic:ml", "storyline") == (
        "machines",
        ["topic:ai", "topic:ml"],
    )
    assert relational_view._cluster_member_topic_ids(served, "tc:gone", "theme") == ("", [])


def test_the_card_readers_come_from_rows(served: Path) -> None:
    from podcast_scraper.search import groupings_served as g

    # A member's label is its shown_label, not the file's.
    assert g.theme_siblings_by_topic(served, "topic:ai") == [{"id": "topic:ml", "label": "ML"}]
    assert [s["id"] for s in g.storyline_siblings_by_topic(served, "topic:ml")] == ["topic:ai"]
    assert g.storyline_anchors(served) == {"thc:machines": "topic:ai"}
    assert g.storyline_member_lift(served) == {"thc:machines": {"topic:ai": 5.0, "topic:ml": 2.0}}
    assert g.storyline_lifecycle(served) == {
        "thc:machines": {
            "aliases": ["thinking machines"],
            "state": "active",
            "last_active_at": "2026-11-16",
        }
    }
    # Two members are under the destination floor of four; with min_members=1 the storyline shows.
    assert g.top_storylines_by_member_count(served) == []
    assert g.top_storylines_by_member_count(served, min_members=1) == [
        {"id": "thc:machines", "label": "machines", "size": 2, "anchor_topic_id": "topic:ai"}
    ]
    assert g.theme_map_by_topic(served)["topic:ml"] == {
        "cluster_id": "tc:ai",
        "cluster_label": "ai",
        "cluster_size": 2,
    }
