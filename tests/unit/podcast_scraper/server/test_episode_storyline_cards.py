"""A storyline card in an ``episodes`` build (CRFC-009, batch 5): its members and episodes are the
storyline's own row, and its perspectives are kept to its episodes; a ``topics`` build's cards are
today's. Two served episodes, "An episode" (ep-1) and "Two" (ep-2), each naming topic:ai and
topic:ml."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper import perf_cache, read_hooks
from podcast_scraper.db import engines
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import groupings
from podcast_scraper.server import relational_view
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY
from tests.unit.podcast_scraper.db.test_db_import_enrich import (
    _corpus,
    _envelope,
    _groupings,
    _json,
    _second_episode,
)
from tests.unit.podcast_scraper.server.test_relational_view_groupings_rows import (
    _refuse,
    _SEAM_READERS,
)


@pytest.fixture(autouse=True)
def _groupings_installed() -> Iterator[None]:
    from podcast_scraper.extensions import Extension, use_extensions
    from podcast_scraper.search.groupings import TopicGroupings

    with use_extensions([Extension(name="groupings-provider", groupings=TopicGroupings())]):
        yield


def _storyline(natural_id: str, label: str, members: list[tuple[str, bool]], **over: Any) -> Any:
    return {
        "cluster_type": "theme",
        "canonical_label": label,
        "graph_compound_parent_id": natural_id,
        "member_count": len(members),
        "members": [
            {"topic_id": t, "anchor": anchor, "lift_to_cluster": 1.0, "news_item_ids": []}
            for t, anchor in members
        ],
        "state": "active",
        "aliases": [],
        "created_at": 1794801386,
        "last_active_at": 1794801386,
        **over,
    }


# thc:recall anchors topic:ai and holds topic:ml, so both map to it; thc:strike holds only
# topic:ai, so no topic maps to it. Each carries its own episode.
_EPISODE_STORYLINES = [
    _storyline(
        "thc:recall", "recall", [("topic:ai", True), ("topic:ml", False)], episode_ids=["ep-1"]
    ),
    _storyline("thc:strike", "strike", [("topic:ai", False)], episode_ids=["ep-2"]),
]


@pytest.fixture
def build(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> Iterator[Callable[..., Path]]:
    @contextmanager
    def hold(_engine: Any) -> Iterator[Connection]:
        yield conn

    def made(proposals_from: str | None = None, storylines: Any = None) -> Path:
        _corpus(tmp_path)
        _second_episode(tmp_path)
        _groupings(tmp_path)
        if storylines is not None:
            data: dict[str, Any] = {"schema_version": "1", "clusters": storylines}
            if proposals_from is not None:
                data["proposals_from"] = proposals_from
            _json(
                tmp_path,
                "enrichments/topic_theme_clusters.json",
                _envelope("topic_theme_clusters", data),
            )
        import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="public")
        shutil.rmtree(tmp_path)
        tmp_path.mkdir()
        monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
        monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
        monkeypatch.setattr(engines, "read_connection", hold)
        from podcast_scraper.server import catalog_cache

        monkeypatch.setattr(catalog_cache, "catalog_token", lambda: "token")
        for name in _SEAM_READERS:
            monkeypatch.setattr(groupings, name, _refuse)
        perf_cache.clear()
        return tmp_path

    yield made
    perf_cache.clear()
    conn.rollback()


def _card(root: Path, storyline_id: str) -> Any:
    return relational_view.build_storyline_card(root, storyline_id, viewer=Viewer.ADMIN)


def _shown(card: Any) -> tuple[list[str], list[str]]:
    return [m.id for m in card.member_topics], sorted(e.title for e in card.episodes)


def test_an_episode_storyline_whose_topics_all_map_elsewhere_has_its_card(
    build: Callable[..., Path],
) -> None:
    root = build("episodes", _EPISODE_STORYLINES)
    card = _card(root, "thc:strike")
    assert card is not None
    assert _shown(card) == (["topic:ai"], ["Two"])


def test_an_episode_storylines_card_lists_its_own_episodes(build: Callable[..., Path]) -> None:
    # Its topics reach both episodes; the storyline is ep-1 alone.
    root = build("episodes", _EPISODE_STORYLINES)
    assert _shown(_card(root, "thc:recall")) == (["topic:ai", "topic:ml"], ["An episode"])
    # The anchor-topic route still resolves through the map.
    assert _card(root, "topic:ml").id == "thc:recall"


def test_a_topics_builds_storyline_card_is_todays(build: Callable[..., Path]) -> None:
    # The same document without proposals_from: members by the map, episodes by member topics.
    root = build(None, _EPISODE_STORYLINES)
    assert _shown(_card(root, "thc:recall")) == (["topic:ai", "topic:ml"], ["An episode", "Two"])
    assert _card(root, "thc:strike") is None


def _asked(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    asked: list[dict[str, Any]] = []

    def record(root: Path, members: Any, **kwargs: Any) -> dict[str, Any]:
        asked.append({"members": list(members), "keep": kwargs.get("keep_episode_ids")})
        return {"perspective_count": 0, "perspectives": []}

    monkeypatch.setattr(read_hooks, "topic_perspectives", record)
    return asked


def test_an_episode_storylines_perspectives_are_kept_to_its_episodes(
    build: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build("episodes", _EPISODE_STORYLINES)
    asked = _asked(monkeypatch)
    for storyline_id in ("thc:recall", "thc:strike"):
        relational_view.build_cluster_perspectives(
            root, storyline_id, "storyline", viewer=Viewer.ADMIN
        )
    assert asked == [
        # The catalog's episode ids (the external item ids), as `keep_episode_ids` takes them.
        {"members": ["topic:ai", "topic:ml"], "keep": {"guid-1"}},
        {"members": ["topic:ai"], "keep": {"guid-2"}},
    ]


def test_a_topics_builds_storyline_perspectives_are_todays(
    build: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = build(None, _EPISODE_STORYLINES)
    asked = _asked(monkeypatch)
    relational_view.build_cluster_perspectives(root, "thc:recall", "storyline", viewer=Viewer.ADMIN)
    assert (
        relational_view.build_cluster_perspectives(
            root, "thc:strike", "storyline", viewer=Viewer.ADMIN
        )
        is None
    )
    assert asked == [{"members": ["topic:ai", "topic:ml"], "keep": None}]


def test_a_gone_ids_successor_is_read_from_the_published_builds_history(
    build: Callable[..., Path],
) -> None:
    # The imported groupings' history: tc:old-ai went to tc:ai (served), tc:gone went nowhere.
    from podcast_scraper.search import groupings_served

    root = build("episodes", _EPISODE_STORYLINES)
    assert groupings_served.cluster_successor(root, "tc:old-ai") == {"kind": "theme", "id": "tc:ai"}
    assert groupings_served.cluster_successor(root, "tc:gone") is None
