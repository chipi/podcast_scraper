"""Served from rows, the corpus KG index and the umbrella guard's topics read no KG file (Player G2).

The app-validation corpus is imported into the test database (``tests._corpus_rows``). The index
is built from the files, then from the rows against a corpus directory that does not exist, and
every map and episode entry is compared. The canonical-id map and the person display are Common's
hooks (``read_hooks``), which read the identity ledger; both builds are given none, so what is
compared is this module's own source of nodes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.identity.display import plain_display
from podcast_scraper.server import app_umbrellas, catalog_cache, feed_signals, kg_index
from tests.integration.conftest import APP_VALIDATION_CORPUS, APP_VALIDATION_ONE_EPISODE_THEMES

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _shape(index: kg_index.KgEntityIndex) -> dict[str, Any]:
    return {
        "episodes": [
            (e.row.metadata_relative_path, e.persons, e.topics, e.orgs) for e in index.episodes
        ],
        "person_to_eps": index.person_to_eps,
        "topic_to_eps": index.topic_to_eps,
        "org_to_eps": index.org_to_eps,
        "person_ref_by_norm": index.person_ref_by_norm,
        "topic_ref_by_norm": index.topic_ref_by_norm,
        "org_ref_by_norm": index.org_ref_by_norm,
    }


def _no_file(*_a: object, **_k: object) -> Any:
    raise AssertionError("served from rows, a KG file was read")


def test_the_kg_index_and_umbrella_topics_from_rows_equal_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    monkeypatch.setattr(kg_index, "_canonical_person_ids", lambda _root: {})
    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    # A topic its items spell two ways (CADR-003 mints one id from both) shows its one entities
    # label from rows; the files hold no entities row, so their build is given the same labels.
    with corpus_rows_settled():
        shown = kg_index.served_shown_labels(("org", "topic"))
    shown_from_rows = kg_index._shown_topic_org_labels
    monkeypatch.setattr(kg_index, "_shown_topic_org_labels", lambda: shown)
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    from_files = kg_index.build_kg_index(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    topics_from_files = app_umbrellas.corpus_episode_topics(APP_VALIDATION_CORPUS)

    monkeypatch.setattr(kg_index, "_shown_topic_org_labels", shown_from_rows)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(kg_index, "load_json_artifact", _no_file)
    monkeypatch.setattr(feed_signals, "_read_kg_artifact", _no_file)
    with corpus_rows_settled():
        from_rows = kg_index.build_kg_index(missing, viewer=Viewer.ADMIN)
        topics_from_rows = app_umbrellas.corpus_episode_topics(missing)

    assert from_files.episodes and from_files.topic_to_eps and from_files.person_to_eps
    assert _shape(from_rows) == _shape(from_files)
    assert topics_from_rows == topics_from_files
    assert any(topics_from_files)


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
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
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
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(kg_index, "load_json_artifact", _no_file)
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


def test_every_shows_feed_signals_from_rows_equal_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The show page's signals (``feed_signals.compute_feed_signals``): each show's top topics,
    people and connectivity from each episode's KG nodes, which served from rows are its
    item_nodes rows, with no KG file read; its themes and storylines from the published cluster
    build. The files' themes come through the groupings extension, which is stood in for with the
    fixture's own themes file, so they are compared with or without one installed (with Common
    8354f46 installed, rows gave none until the themes read the build)."""
    import json

    from podcast_scraper.search import groupings
    from tests._corpus_rows import corpus_rows_settled

    themes = json.loads(
        (APP_VALIDATION_CORPUS / "search" / "topic_clusters.json").read_text(encoding="utf-8")
    )
    themes["clusters"] = [
        c
        for c in themes["clusters"]
        if c["graph_compound_parent_id"] not in APP_VALIDATION_ONE_EPISODE_THEMES
    ]
    monkeypatch.setattr(groupings, "load_theme_payload", lambda _root: themes)
    missing = tmp_path / "no-corpus-here"
    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    feeds = sorted({r.feed_id for r in rows if r.has_kg and r.feed_id})
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    from_files = {
        f: feed_signals.compute_feed_signals(
            APP_VALIDATION_CORPUS, f, viewer=Viewer.PUBLIC
        ).model_dump(exclude={"path"})
        for f in feeds
    }
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(feed_signals, "_read_kg_artifact", _no_file)
    # The stand-in is the files' only: served from rows no themes file may be read.
    monkeypatch.setattr(groupings, "load_theme_payload", lambda _root: None)
    with corpus_rows_settled():
        from_rows = {
            f: feed_signals.compute_feed_signals(missing, f, viewer=Viewer.PUBLIC).model_dump(
                exclude={"path"}
            )
            for f in feeds
        }
    assert len(feeds) > 3
    assert all(s["top_topics"] for s in from_files.values())
    assert any(s["key_people"] for s in from_files.values())
    assert any(s["dominant_themes"] for s in from_files.values())
    assert any(s["dominant_storylines"] for s in from_files.values())
    differ: list[str] = []

    def walk(path: str, x: Any, y: Any) -> None:
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y), key=str):
                walk(f"{path}.{k}", x.get(k), y.get(k))
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (xi, yi) in enumerate(zip(x, y)):
                walk(f"{path}[{i}]", xi, yi)
        elif x != y:
            differ.append(f"{path}: rows {x!r} files {y!r}"[:300])

    walk("", from_rows, from_files)
    assert differ == []


def _index_ids(index: kg_index.KgEntityIndex) -> kg_index.KgEntityIds:
    return kg_index.KgEntityIds(
        topics=frozenset(index.topic_to_eps) | frozenset(index.topic_to_arts),
        persons=frozenset(index.person_to_eps) | frozenset(index.person_to_arts),
        organizations=frozenset(index.org_to_eps) | frozenset(index.org_to_arts),
    )


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
@pytest.mark.parametrize("rows", [False, True])
def test_the_entity_ids_are_the_kg_index_s_without_building_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, viewer: Viewer, rows: bool
) -> None:
    """``kg_entity_ids``: the ids the index holds an entity under, each kind, episodes and other
    items alike, without the index (the board summarizer's reference pass, 2026-12-23: the index
    was 315 of its 557 MiB on the rehearsal clone, for these three sets)."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    # An earlier test's index, kept under its own root, is not one this test built.
    perf_cache.clear(kg_index._INDEX_NS)
    root = APP_VALIDATION_CORPUS
    if rows:
        monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
        monkeypatch.setattr(kg_index, "load_json_artifact", _no_file)
        root = tmp_path / "no-corpus-here"
    else:
        monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    with corpus_rows_settled():
        expected = _index_ids(kg_index.build_kg_index(root, viewer=viewer))
        got = kg_index.kg_entity_ids(root, viewer=viewer)
    assert expected.topics and expected.persons
    assert got == expected
    assert not perf_cache._STORE.get(kg_index._INDEX_NS)
