"""Served from rows, the KG index and the umbrella guard count a topic or org under its canonical
id (plan row 12, folded into row 16): a thing written under two ids is one thing on every card."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.identity.display import plain_display
from podcast_scraper.server import app_umbrellas, kg_index
from podcast_scraper.server.schemas import AppEntity, AppTopic
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401


def _org(n: str) -> AppEntity:
    return AppEntity(id=f"org:{n}", name=n.title(), kind="org")


def test_the_kg_index_lists_a_topic_and_an_org_once_under_their_canonical_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(kg_index, "corpus_served_from_rows", lambda: True)
    monkeypatch.setattr(
        kg_index,
        "served_entity_id_map",
        lambda types: {"topic:ai-2": "topic:ai", "org:acme-inc": "org:acme"},
    )
    monkeypatch.setattr(kg_index, "_canonical_person_ids", lambda _root: {})
    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    monkeypatch.setattr(kg_index, "cached_catalog", lambda _root, **_k: [])
    both = [AppTopic(id="topic:ai", label="AI"), AppTopic(id="topic:ai-2", label="AI again")]
    only_alias = [AppTopic(id="topic:ai-2", label="AI again")]
    rows: list[Any] = [object(), object()]
    monkeypatch.setattr(
        kg_index,
        "iter_kg_entities",
        lambda _root, _rows: iter(
            [
                (rows[0], [], [_org("acme"), _org("acme-inc")], both),
                (rows[1], [], [_org("acme-inc")], only_alias),
            ]
        ),
    )
    index = kg_index.build_kg_index(tmp_path, viewer=Viewer.ADMIN)
    assert [t.id for t in index.episodes[0].topics] == ["topic:ai"]
    assert [t.id for t in index.episodes[1].topics] == ["topic:ai"]
    assert [o.id for o in index.episodes[0].orgs] == ["org:acme"]
    assert index.topic_to_eps == {"topic:ai": [0, 1]}
    assert index.org_to_eps == {"org:acme": [0, 1]}


def test_the_kg_index_from_files_leaves_topic_and_org_ids_as_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(kg_index, "corpus_served_from_rows", lambda: False)
    assert kg_index._canonical_topic_org_ids() == {}


def _episodes(*sets: set[str]) -> list[frozenset[str]]:
    return [frozenset(s) for s in sets]


def test_from_files_a_topic_written_under_two_ids_is_two_topics_for_the_umbrella_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Ten episodes name the topic as ``topic:a``, eight as ``topic:a-alias``: neither id alone
    reaches nine tenths. The files hold one id per topic as written; served from rows the topic
    is ``intents.umbrella``'s (below)."""
    episodes = _episodes(*([{"topic:a"}] * 10 + [{"topic:a-alias"}] * 8 + [{"topic:z"}] * 2))
    monkeypatch.setattr(app_umbrellas, "corpus_episode_topics", lambda _root: episodes)
    from podcast_scraper.search import groupings

    monkeypatch.setattr(groupings, "theme_map_by_topic", lambda _root: {})
    monkeypatch.setattr(groupings, "storyline_map_by_topic", lambda _root: {})
    monkeypatch.setattr(app_umbrellas, "_canonical_topics", lambda: {})
    assert app_umbrellas.umbrella_tokens(tmp_path / "files") == frozenset()


def test_the_umbrella_constants_are_the_data_layers() -> None:
    from podcast_scraper.db import intents

    assert app_umbrellas.UMBRELLA_TOPIC_SHARE == intents.UMBRELLA_SHARE == 0.9
    assert app_umbrellas.UMBRELLA_MIN_EPISODES == intents.UMBRELLA_MIN_ITEMS == 20


def _index_of_two_episodes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setattr(kg_index, "corpus_served_from_rows", lambda: True)
    monkeypatch.setattr(
        kg_index,
        "served_entity_id_map",
        lambda types: {"topic:ai-2": "topic:ai", "org:acme-inc": "org:acme"},
    )
    monkeypatch.setattr(
        kg_index,
        "served_shown_labels",
        lambda types: {
            "topic:ai": "Artificial Intelligence",
            "topic:ai-2": "Artificial Intelligence",
            "org:acme": "Acme",
            "org:acme-inc": "Acme",
        },
        raising=False,
    )
    monkeypatch.setattr(kg_index, "_canonical_person_ids", lambda _root: {})
    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    monkeypatch.setattr(kg_index, "cached_catalog", lambda _root, **_k: [])
    rows: list[Any] = [object(), object()]
    monkeypatch.setattr(
        kg_index,
        "iter_kg_entities",
        lambda _root, _rows: iter(
            [
                (
                    rows[0],
                    [],
                    [_org("acme-inc")],
                    [AppTopic(id="topic:ai-2", label="AI again")],
                ),
                (rows[1], [], [_org("acme")], [AppTopic(id="topic:ai", label="AI")]),
            ]
        ),
    )
    return kg_index.build_kg_index(tmp_path, viewer=Viewer.ADMIN)


def test_a_written_topic_or_org_id_finds_its_canonicals_episodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index = _index_of_two_episodes(monkeypatch, tmp_path)
    assert [e.row for e in index.topic_episodes("topic:ai-2")] == [
        e.row for e in index.topic_episodes("topic:ai")
    ]
    assert len(index.topic_episodes("topic:ai-2")) == 2
    assert len(index.org_episodes("org:acme-inc")) == 2
    assert index.topic_episodes("topic:unknown") == []


def test_a_canonical_topic_or_org_card_name_is_the_shown_label_not_the_first_written_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index = _index_of_two_episodes(monkeypatch, tmp_path)
    assert {t.label for e in index.episodes for t in e.topics} == {"Artificial Intelligence"}
    assert {o.name for e in index.episodes for o in e.orgs} == {"Acme"}
    assert index.topic_ref_by_norm["artificial intelligence"].id == "topic:ai"


def test_the_rows_scan_of_a_topic_matches_a_written_id_and_its_canonical_alike(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from podcast_scraper.server import relational_view

    index = _index_of_two_episodes(monkeypatch, tmp_path)
    monkeypatch.setattr(relational_view, "get_kg_index", lambda _root, **_k: index)
    row: Any = object()
    monkeypatch.setattr(
        relational_view,
        "iter_kg_entities",
        lambda _root, _rows: iter([(row, [], [], [AppTopic(id="topic:ai-2", label="AI again")])]),
    )
    by_alias = relational_view._topic_episodes(tmp_path, "topic:ai-2", [row], viewer=Viewer.PUBLIC)
    by_canonical = relational_view._topic_episodes(
        tmp_path, "topic:ai", [row], viewer=Viewer.PUBLIC
    )
    assert by_alias == by_canonical
    [(_, _, topics)] = by_alias
    assert [(t.id, t.label) for t in topics] == [("topic:ai", "Artificial Intelligence")]


def _rows_umbrella_fixture(monkeypatch: pytest.MonkeyPatch, conn: Any) -> set[int]:  # noqa: F811
    """The data layer's fixture (20 served KG items, 18 carrying topic:u under two written ids),
    served to ``app_umbrellas`` as the ``corpus_ro`` engine would."""
    from contextlib import contextmanager

    from sqlalchemy import insert

    from podcast_scraper.db import engines
    from podcast_scraper.db.schema import item_nodes
    from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source
    from tests.unit.podcast_scraper.db.test_db_intents import _typed

    source = _source(conn, audience="public")
    topic = _typed(conn, "topic:u", "topic", "U")
    alias = _typed(conn, "topic:u-alias", "topic", "U again", canonical_id=topic)
    for k in range(20):
        item = _item(conn, source, str(k), served=1, has_kg=True, audience="public")
        if k < 18:
            conn.execute(
                insert(item_nodes),
                [
                    {"item_id": item, "entity_id": topic, "position": 0},
                    {"item_id": item, "entity_id": alias, "position": 1},
                ],
            )

    @contextmanager
    def served(_engine: Any) -> Any:
        yield conn

    monkeypatch.setattr(engines, "read_connection", served)
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr("podcast_scraper.db.settings.corpus_served_from_rows", lambda: True)
    monkeypatch.setattr(app_umbrellas, "corpus_episode_topics", lambda _root: [])
    # The rows token is the catalog's, held for seconds across tests and read through the real
    # engine: not what this test is about.
    monkeypatch.setattr(app_umbrellas.perf_cache, "corpus_mtime", lambda _root: 1.0)
    from podcast_scraper.search import groupings

    monkeypatch.setattr(groupings, "theme_map_by_topic", lambda _root: {})
    monkeypatch.setattr(groupings, "storyline_map_by_topic", lambda _root: {})
    monkeypatch.setattr(
        app_umbrellas, "_canonical_topics", lambda: {"topic:u-alias": "topic:u"}, raising=False
    )
    return {topic}


def test_served_from_rows_the_umbrella_topics_are_the_data_layers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, conn: Any  # noqa: F811
) -> None:
    from podcast_scraper.db import intents

    expected_ids = _rows_umbrella_fixture(monkeypatch, conn)
    assert intents.umbrella(conn) == expected_ids
    assert app_umbrellas.umbrella_tokens(tmp_path / "rows-parity") == {"topic:u", "topic:u-alias"}
    conn.rollback()


def test_a_failing_corpus_ro_is_logged_not_swallowed_by_the_umbrella_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from podcast_scraper.db import engines

    def refuse() -> None:
        raise RuntimeError("corpus_ro is down")

    monkeypatch.setattr("podcast_scraper.db.settings.corpus_served_from_rows", lambda: True)
    monkeypatch.setattr(engines, "corpus_ro_engine", refuse)
    monkeypatch.setattr(app_umbrellas, "corpus_episode_topics", lambda _root: [])
    monkeypatch.setattr(app_umbrellas, "_canonical_topics", lambda: {})
    monkeypatch.setattr(app_umbrellas.perf_cache, "corpus_mtime", lambda _root: 1.0)
    with caplog.at_level("WARNING"):
        assert app_umbrellas.umbrella_tokens(tmp_path / "rows-down") == frozenset()
    assert "corpus_ro is down" in caplog.text
