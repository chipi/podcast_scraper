"""Unit tests for the inverted KG entity index (relational-card perf remediation).

Guards the perf contract that makes person/topic/entity-search O(matches): the index is built once
per ingest (not per request), invalidates when the corpus changes, and its inverted maps + label
refs are correct. Card-output parity itself is covered by ``test_app_relational_view`` (which now
runs through this index on the default path).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.kg.v3_file import to_v3_file
from podcast_scraper.server import kg_index
from tests._corpus_rows import publish_corpus

pytestmark = [pytest.mark.unit]


def _write_episode(
    root: Path,
    *,
    stem: str,
    episode_id: str,
    persons: list[tuple[str, str]],
    topics: list[tuple[str, str]],
    extra_nodes: tuple[dict, ...] = (),
) -> None:
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    doc = {
        # An English show, as every prod feed declares one (S5b: an untagged show's people join
        # only when their names are equal).
        "feed": {"feed_id": "f1", "title": "Show", "language": "en"},
        "episode": {
            "episode_id": episode_id,
            "title": episode_id,
            "published_date": "2024-01-01T00:00:00",
        },
        "content": {"transcript_file_path": f"transcripts/{stem}.txt"},
    }
    (root / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    nodes = [{"id": pid, "type": "Person", "properties": {"name": n}} for pid, n in persons]
    nodes += [{"id": tid, "type": "Topic", "properties": {"label": la}} for tid, la in topics]
    nodes += list(extra_nodes)
    (root / "metadata" / f"{stem}.kg.json").write_text(
        json.dumps(to_v3_file({"episode_id": episode_id, "nodes": nodes})), encoding="utf-8"
    )


def _stamp(root: Path, mtime: float) -> None:
    """The ingest: the corpus's rows are published as the files stand, moving the catalog token."""
    stamp = root / "corpus_run_summary.json"
    stamp.write_text("{}", encoding="utf-8")
    import os

    os.utime(stamp, (mtime, mtime))
    publish_corpus(root)


@pytest.fixture(autouse=True)
def _fresh_cache():
    perf_cache.clear()
    yield
    perf_cache.clear()


def _corpus(root: Path) -> None:
    _write_episode(
        root,
        stem="0001",
        episode_id="e1",
        persons=[("person:jane", "Jane Doe"), ("person:bob", "Bob")],
        topics=[("topic:ai", "AI")],
    )
    _write_episode(
        root,
        stem="0002",
        episode_id="e2",
        persons=[("person:jane", "Jane Doe")],
        topics=[("topic:ai", "AI"), ("topic:ml", "Machine Learning")],
    )


def test_inverted_maps_and_label_refs(tmp_path: Path) -> None:
    _corpus(tmp_path)
    _stamp(tmp_path, 1_000_000.0)
    idx = kg_index.get_kg_index(tmp_path, viewer=Viewer.ADMIN)

    # Jane is in both episodes; Bob in one; ai in both; ml in one.
    assert len(idx.person_episodes("person:jane")) == 2
    assert len(idx.person_episodes("person:bob")) == 1
    assert len(idx.topic_episodes("topic:ai")) == 2
    assert len(idx.topic_episodes("topic:ml")) == 1
    assert idx.person_episodes("person:nobody") == []

    # Normalized-label refs resolve case/punctuation-insensitively.
    assert idx.person_ref_by_norm["jane doe"].id == "person:jane"
    assert idx.topic_ref_by_norm["machine learning"].id == "topic:ml"


def test_index_built_once_then_cached(tmp_path: Path, monkeypatch) -> None:
    _corpus(tmp_path)
    _stamp(tmp_path, 1_000_000.0)
    calls = [0]
    real = kg_index.build_kg_index

    def _counting(root: Path, **kw):
        calls[0] += 1
        return real(root, **kw)

    monkeypatch.setattr(kg_index, "build_kg_index", _counting)
    for _ in range(6):
        kg_index.get_kg_index(tmp_path, viewer=Viewer.ADMIN)
    assert calls[0] == 1, "the KG index was rebuilt on a cache hit (per-request KG parse is back)"


def test_index_invalidates_on_ingest(tmp_path: Path) -> None:
    _corpus(tmp_path)
    _stamp(tmp_path, 1_000_000.0)
    assert len(kg_index.get_kg_index(tmp_path, viewer=Viewer.ADMIN).topic_episodes("topic:ml")) == 1

    # A new episode about ml lands and the ingest stamp advances.
    _write_episode(
        tmp_path,
        stem="0003",
        episode_id="e3",
        persons=[("person:carol", "Carol")],
        topics=[("topic:ml", "Machine Learning")],
    )
    _stamp(tmp_path, 2_000_000.0)
    assert len(kg_index.get_kg_index(tmp_path, viewer=Viewer.ADMIN).topic_episodes("topic:ml")) == 1
    assert perf_cache.wait_for_rebuilds()
    idx = kg_index.get_kg_index(tmp_path, viewer=Viewer.ADMIN)
    assert len(idx.topic_episodes("topic:ml")) == 2, "a stale KG index hid the new episode"
    assert idx.person_ref_by_norm["carol"].id == "person:carol"


class TestSpellingVariantsCollapseInTheAppIndex:
    """Two spellings of one name are one person on the cards (#2056).

    THE REPORTED DEFECT, read off production. Both spellings exist as separate ids on
    one show::

        person:<name>          episodes 34e47cf8, 530a274b, e4ebaa91
        person:<misspelling>   episodes 1f41bb8a, 916c5e0a, 0efb210b, 67fac3b8, 8fe5cec4, 59027622

    Same show, different episodes. So this is NOT blocked on matcher precision: the resolver
    already matches the pair and ``same_show_required=True`` already permits it, because the two
    ids share a show. Nothing was wrong with the matcher — it was never consulted.

    ``build_kg_index`` reads entities straight out of each ``*.kg.json`` via ``iter_kg_entities``
    and canonicalises NOTHING. Only ``search/corpus_graph.py`` and the CIL query helpers apply
    ``build_entity_id_map``; the consumer relational cards ("Related people") bypass both. That is
    candidate 2 in #2056 — "the surface may not go through CorpusGraph" — confirmed.

    The index is the right place to fix it: it is already a once-per-ingest cached full corpus
    pass, so folding the canonical map in costs nothing per request.
    """

    @staticmethod
    def _episode_on_show(root: Path, *, stem: str, episode_id: str, persons, show: str) -> None:
        """Like ``_write_episode`` but with an Episode NODE carrying ``podcast_id``.

        ``collect_entity_candidates`` reads an entity's show from that node, and
        ``same_show_required=True`` compares only entities that share one. Every one of the 287
        production artifacts checked has it; a fixture without it silently disables the merge and
        would make this test pass or fail for the wrong reason.
        """
        episode = {
            "id": f"episode:{episode_id}",
            "type": "Episode",
            "properties": {"podcast_id": show, "title": episode_id},
        }
        _write_episode(
            root,
            stem=stem,
            episode_id=episode_id,
            persons=persons,
            topics=[("topic:ai", "AI")],
            extra_nodes=(episode,),
        )

    def _two_spellings(self, root: Path) -> None:
        self._episode_on_show(
            root,
            stem="0001",
            episode_id="e1",
            persons=[("person:theo-jaffee", "Theo Jaffee")],
            show="show:a16z",
        )
        self._episode_on_show(
            root,
            stem="0002",
            episode_id="e2",
            persons=[("person:theo-jaffe", "Theo Jaffe")],
            show="show:a16z",
        )
        # A second episode: two one-episode near spellings with no other evidence are not joined
        # (record s5d), as in production, where one spelling has six episodes.
        self._episode_on_show(
            root,
            stem="0003",
            episode_id="e3",
            persons=[("person:theo-jaffe", "Theo Jaffe")],
            show="show:a16z",
        )
        _stamp(root, 1000.0)

    def test_without_a_ledger_the_two_spellings_stay_two(self, tmp_path: Path) -> None:
        # No ledger means no cross-episode joins, never the in-memory build.
        self._two_spellings(tmp_path)
        index = kg_index.build_kg_index(tmp_path, viewer=Viewer.ADMIN)
        assert len({pid for pid in index.person_to_eps if "jaffe" in pid}) == 2

    def test_two_different_people_are_still_two(self, tmp_path: Path) -> None:
        # The canonical map must not become a blunt instrument on this surface either.
        self._episode_on_show(
            tmp_path,
            stem="0001",
            episode_id="e1",
            persons=[("person:albert-einstein", "Albert Einstein")],
            show="show:a16z",
        )
        self._episode_on_show(
            tmp_path,
            stem="0002",
            episode_id="e2",
            persons=[("person:robert-jensen", "Robert Jensen")],
            show="show:a16z",
        )
        _stamp(tmp_path, 1000.0)
        index = kg_index.build_kg_index(tmp_path, viewer=Viewer.ADMIN)
        assert "person:albert-einstein" in index.person_to_eps
        assert "person:robert-jensen" in index.person_to_eps


def test_a_spelling_resolves_to_the_label_its_own_items_show(tmp_path: Path) -> None:
    """One person under three spellings: each spelling resolves to the person with that spelling's
    label, so interest search can name them by the spelling the query matched (Player's
    test_interest_search_lists_a_person_once_under_their_best_matching_name, red on 80dda748c)."""
    from podcast_scraper.content_types import entity_types

    for n, name in enumerate(("Majane Doe", "Dr Jane Doe", "Jane Doe")):
        _write_episode(
            tmp_path,
            stem=f"000{n}",
            episode_id=f"e{n}",
            persons=[("person:jane-doe", name)],
            topics=[],
        )
    _stamp(tmp_path, 1_000_000.0)
    idx = kg_index.get_kg_index(tmp_path, viewer=Viewer.ADMIN)
    for name in ("Majane Doe", "Dr Jane Doe", "Jane Doe"):
        ref = idx.resolve("person", kg_index.normalize_label(name), entity_types())
        assert ref is not None and (ref.id, ref.label) == ("person:jane-doe", name)
    from podcast_scraper.server import relational_view

    hits = relational_view.search_interests(tmp_path, "person", "jane")
    assert [(h.id, h.label) for h in hits] == [("person:jane-doe", "Jane Doe")]


def test_an_unpublished_shows_entities_reach_no_public_reader_while_the_index_rebuilds(
    tmp_path: Path, monkeypatch
) -> None:
    """RFC-138 §3 (database, 2026-12-12): on rows the index's token is the catalog token, which an
    unpublish moves, and the index is read stale while it rebuilds. The public index built before
    the unpublish named the show's people, so the first public reads after it did too. The
    background rebuild is held until the reads are done, so a stale read would be the stale
    index; a reader the guard turns away builds the current one itself."""
    import threading

    from podcast_scraper.db import settings
    from podcast_scraper.server import catalog_cache

    perf_cache.clear()
    token = [1.0]
    hidden: list[frozenset[int]] = [frozenset()]
    rebuilt = threading.Event()

    def build(_root: Path, *, viewer: Viewer) -> frozenset[str]:
        if threading.current_thread().name == "perf-cache-rebuild":
            rebuilt.wait(timeout=10)
        shows = {1: "person:host", 2: "person:review-guest"}
        seen = viewer.sees_review
        return frozenset(p for i, p in shows.items() if seen or i not in hidden[0])

    monkeypatch.setattr(settings, "corpus_served_from_rows", lambda: True)
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: token[0])
    monkeypatch.setattr(catalog_cache, "_not_public_items", lambda: hidden[0])
    monkeypatch.setattr(kg_index, "build_kg_index", build)

    def names(viewer: Viewer) -> Any:
        return kg_index.get_kg_index(tmp_path, viewer=viewer)

    try:
        assert "person:review-guest" in names(Viewer.PUBLIC)
        catalog_cache.hidden_items()  # as every public catalog read before the unpublish does
        hidden[0], token[0] = frozenset({2}), 2.0  # the unpublish and its revision bump
        assert "person:review-guest" not in names(Viewer.PUBLIC)
        assert "person:review-guest" in names(Viewer.ADMIN)
    finally:
        rebuilt.set()
        perf_cache.wait_for_rebuilds()
        perf_cache.clear()
