"""Served from rows, the corpus KG index and the umbrella guard's topics read no KG file (Player G2).

The app-validation corpus is imported into the test database (``tests._corpus_rows``). The index
is built from the rows against a corpus directory that does not exist, and its episodes and the
umbrella guard's topics are compared with what the KG files hold. The canonical-id map and the person display are Common's
hooks (``read_hooks``), which read the identity ledger; both builds are given none, so what is
compared is this module's own source of nodes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.identity.display import plain_display
from podcast_scraper.server import app_umbrellas, catalog_cache, feed_signals, kg_index
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _no_file(*_a: object, **_k: object) -> Any:
    raise AssertionError("served from rows, a KG file was read")


def test_the_kg_index_and_umbrella_topics_from_rows_equal_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.enrichment.enrichers._loaders import nodes_of_type
    from podcast_scraper.kg.as_v3 import kg_as_v3
    from podcast_scraper.server.kg_view import entities_from_kg
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    monkeypatch.setattr(kg_index, "_canonical_person_ids", lambda _root: {})
    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    assert rows
    # What each episode's KG file holds, read here as the index once read it.
    people = plain_display(APP_VALIDATION_CORPUS)
    in_files = [
        (r.metadata_relative_path, r.kg_relative_path)
        for r in rows
        if r.has_kg and r.kg_relative_path
    ]
    episodes_in_files = []
    topics_in_files = []
    for metadata, kg in in_files:
        artifact = kg_as_v3(json.loads((APP_VALIDATION_CORPUS / kg).read_text(encoding="utf-8")))
        persons, orgs, topics = entities_from_kg(artifact, people=people)
        episodes_in_files.append((metadata, persons, topics, orgs))
        topics_in_files.append(
            frozenset(str(n["id"]) for n in nodes_of_type(artifact, "Topic") if n.get("id"))
        )

    with corpus_rows_settled():
        index = kg_index.build_kg_index(missing, viewer=Viewer.ADMIN)
        entities = list(kg_index.iter_kg_entities(missing, rows))
        topics_from_rows = app_umbrellas.corpus_episode_topics(missing)

    # The index then folds topics and orgs under their canonical ids (rows only), so the episodes'
    # entities are compared as the KG gives them, before that.
    assert episodes_in_files and index.topic_to_eps and index.person_to_eps
    assert len(index.episodes) == len(episodes_in_files)
    assert [
        (r.metadata_relative_path, persons, topics, orgs) for r, persons, orgs, topics in entities
    ] == episodes_in_files
    assert topics_from_rows == topics_in_files
    assert any(topics_in_files)


def test_the_news_items_kg_nodes_from_rows_read_no_whole_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Row 1 (the KG index build, 2026-12-26): the news items' entity nodes from rows are what
    ``news_items.kg_nodes`` gives for their whole artifacts, a byline author's ``role`` included,
    read from the nodes and the bylines alone: the whole artifacts (items, edges, bylines, built
    documents) were 6.2 s of the index's 25 s on the rehearsal clone."""
    from podcast_scraper import news_items
    from podcast_scraper.db import artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server import news_access
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    with corpus_rows_settled():
        items = news_access.cached_served_items(missing, viewer=Viewer.ADMIN)
        ids = news_access._served_rows(missing)["ids"]
        with read_connection(corpus_ro_engine()) as conn:
            whole = artifacts_from_rows.kg_artifacts_from_rows(
                conn, [ids[i["item_id"]] for i in items]
            )
        expected = {
            i["item_id"]: news_items.kg_nodes(whole.get(ids[i["item_id"]]) or {}) for i in items
        }

        def whole_artifacts(*_a: object, **_k: object) -> Any:
            raise AssertionError("the news nodes read whole artifacts")

        monkeypatch.setattr(artifacts_from_rows, "kg_artifacts_from_rows", whole_artifacts)
        got = news_access._kg_nodes_from_rows(missing, [i["item_id"] for i in items])
    assert got == expected
    assert any(n.get("role") == "author" for nodes in got.values() for n in nodes)


# CADR-003 merges: each id's items spell it these ways; rows show the first (its entities label).
_MERGED_SPELLINGS = {
    "topic:effect-order-second": ("second-order effects", "second-order effect"),
    "topic:excavation-slope": ("excavation slope", "slope excavation"),
    "topic:failure-mode-tooling": ("tooling failure modes", "tooling failure mode"),
    "topic:framing-off-trade": ("framing trade-offs", "trade-off framing"),
    "topic:platform-tooling": ("tooling platforms", "platform tooling"),
}


def test_a_merged_topic_from_rows_is_found_by_each_of_its_spellings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Served from rows a merged topic shows its one label, and each spelling its items wrote is
    still a search key for it, as each item's spelling was from the files."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setattr(kg_index, "_canonical_person_ids", lambda _root: {})
    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    with corpus_rows_settled():
        index = kg_index.build_kg_index(tmp_path / "no-corpus-here", viewer=Viewer.ADMIN)

    found = {
        spelling: index.topic_ref_by_norm.get(kg_index.normalize_label(spelling))
        for spellings in _MERGED_SPELLINGS.values()
        for spelling in spellings
    }
    assert {s: (r.id, r.label) if r else None for s, r in found.items()} == {
        s: (tid, spellings[0]) for tid, spellings in _MERGED_SPELLINGS.items() for s in spellings
    }


def test_every_shows_feed_signals_are_read_from_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The show page's signals (``feed_signals.compute_feed_signals``): each show's top topics,
    people and connectivity from each episode's KG nodes, which are its item_nodes rows, with no KG
    file read; its themes and storylines from the published cluster build, with no themes file
    read, against a corpus directory that does not exist."""
    from podcast_scraper.extensions import Extension, use_extensions
    from podcast_scraper.search import groupings
    from podcast_scraper.search.groupings import TopicGroupings
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    feeds = sorted({r.feed_id for r in rows if r.has_kg and r.feed_id})
    monkeypatch.setattr(groupings, "load_theme_payload", _no_file)
    # Rows give themes and storylines only while an installed extension provides groupings.
    with use_extensions([Extension(name="groupings-provider", groupings=TopicGroupings())]):
        with corpus_rows_settled():
            from_rows = {
                f: feed_signals.compute_feed_signals(missing, f, viewer=Viewer.PUBLIC).model_dump(
                    exclude={"path"}
                )
                for f in feeds
            }
    assert len(feeds) > 3
    assert all(s["top_topics"] for s in from_rows.values())
    assert any(s["key_people"] for s in from_rows.values())
    assert any(s["dominant_themes"] for s in from_rows.values())
    assert any(s["dominant_storylines"] for s in from_rows.values())
    assert not missing.exists()


def _index_ids(index: kg_index.KgEntityIndex) -> kg_index.KgEntityIds:
    return kg_index.KgEntityIds(
        topics=frozenset(index.topic_to_eps) | frozenset(index.topic_to_arts),
        persons=frozenset(index.person_to_eps) | frozenset(index.person_to_arts),
        organizations=frozenset(index.org_to_eps) | frozenset(index.org_to_arts),
    )


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
def test_the_entity_ids_are_the_kg_index_s_without_building_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, viewer: Viewer
) -> None:
    """``kg_entity_ids``: the ids the index holds an entity under, each kind, episodes and other
    items alike, without the index (the board summarizer's reference pass, 2026-12-23: the index
    was 315 of its 557 MiB on the rehearsal clone, for these three sets)."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    # An earlier test's index, kept under its own root, is not one this test built.
    perf_cache.clear(kg_index._INDEX_NS)
    root = tmp_path / "no-corpus-here"
    with corpus_rows_settled():
        expected = _index_ids(kg_index.build_kg_index(root, viewer=viewer))
        got = kg_index.kg_entity_ids(root, viewer=viewer)
    assert expected.topics and expected.persons
    assert got == expected
    assert not perf_cache._STORE.get(kg_index._INDEX_NS)


_JOINED = {"topic:reliability": "topic:system-thinking"}


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
def test_the_episode_links_are_the_kg_index_s_without_building_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, viewer: Viewer
) -> None:
    """``kg_episode_links``: the index's episodes in its order, each topic's episodes under its
    canonical, the written-to-canonical topic ids and each episode's people with their roles,
    without the index (the trend: the public index was 10.3 of a 20.1 s cold
    ``/api/corpus/trending`` on the prod-shaped copy, 2026-12-30)."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    # Two of the fixture's topics joined, so both builders fold one into the other.
    monkeypatch.setattr(kg_index, "_canonical_topic_org_ids", lambda: dict(_JOINED))
    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    perf_cache.clear(kg_index._INDEX_NS)
    perf_cache.clear(kg_index._EPISODE_LINKS_NS)
    real_catalog = kg_index.cached_catalog

    def catalog(root: Path, *, viewer: Viewer) -> Any:
        # The public misses an episode the admin sees, as an item in review would be.
        rows = real_catalog(root, viewer=viewer)
        hidden = next(r for r in rows if r.has_kg and r.item_id is not None)
        return [r for r in rows if r is not hidden] if viewer is Viewer.PUBLIC else rows

    monkeypatch.setattr(kg_index, "cached_catalog", catalog)
    root = tmp_path / "no-corpus-here"
    with corpus_rows_settled():
        admin_rows = len(kg_index.build_kg_index(root, viewer=Viewer.ADMIN).episodes)
        public_rows = len(kg_index.build_kg_index(root, viewer=Viewer.PUBLIC).episodes)
        assert public_rows == admin_rows - 1
        # Two of the fixture's people joined as well: the first two the index holds.
        first, second = sorted(kg_index.build_kg_index(root, viewer=viewer).person_to_eps)[:2]
        monkeypatch.setattr(kg_index, "_canonical_person_ids", lambda root: {second: first})
        index = kg_index.build_kg_index(root, viewer=viewer)
        got = kg_index.kg_episode_links(root, viewer=viewer)
    assert second not in index.person_to_eps and first in index.person_to_eps
    assert "topic:reliability" not in index.topic_to_eps
    assert index.topic_to_eps["topic:system-thinking"]
    assert any(p.role for e in index.episodes for p in e.persons)
    assert got.rows == [e.row for e in index.episodes]
    assert got.topic_to_eps == index.topic_to_eps
    assert got.canonical_of == index.canonical_of
    assert got.persons == [tuple((p.id, p.role) for p in e.persons) for e in index.episodes]
    assert not perf_cache._STORE.get(kg_index._INDEX_NS)


def test_the_episode_links_read_no_org_spelling_or_other_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cold path's work, pinned: no index build, no other content type's items, no spellings
    or refs (the 2.6 s of other items and the spellings were most of the index's 10.3 s)."""
    from tests._corpus_rows import corpus_rows_settled

    def refuse(*_a: object, **_k: object) -> Any:
        raise AssertionError("the episode links built more than their topics and people")

    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    monkeypatch.setattr(kg_index, "build_kg_index", refuse)
    monkeypatch.setattr(kg_index, "_other_items", refuse)
    monkeypatch.setattr(kg_index, "_spell", refuse)
    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    perf_cache.clear(kg_index._EPISODE_LINKS_NS)
    with corpus_rows_settled():
        got = kg_index.kg_episode_links(tmp_path / "no-corpus-here", viewer=Viewer.PUBLIC)
    assert got.topic_to_eps and any(got.persons)
