"""Served from rows, a scoped graph answers its subject as the whole graph does (plan row 49, item 1).

The oracle is ``CorpusGraph.build`` over every served item of the app-validation corpus, with the GI
layer read by Common's ``graph_artifacts`` hook when Common is installed, else read from rows as
that hook reads it (``gi_artifacts_from_rows`` over the served items with GI), and the same
identity map, display and topic spellings. For each person
and topic of that graph, ``scoped_corpus_graph`` over the items naming it, under the cap, must give
the same nodes and the same relational answers about it. A scope's build is a fixed number of
statements however many items it holds."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine

from podcast_scraper import perf_cache, read_hooks
from podcast_scraper.content_types import gi_content_types
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import relational_queries as rq, scoped_graph
from podcast_scraper.search.corpus_graph import CorpusGraph
from podcast_scraper.server import catalog_cache
from tests._corpus_graph import graph_of
from tests._corpus_rows import corpus_rows_settled
from tests.integration.conftest import APP_VALIDATION_CORPUS
from tests.unit.search.test_scoped_graph_hosts import _assert_as_whole

pytestmark = [pytest.mark.integration]

PERSON_ANSWERS = (rq.positions_of, rq.insights_about, rq.topics_of)
TOPIC_ANSWERS = (rq.who_said, rq.cross_show_synthesis, rq.entities_in_topic, rq.related_topics)


def _served_gi(corpus_dir: Path, *, validate: bool) -> Iterator[Tuple[str, Dict[str, Any]]]:
    from podcast_scraper.db import intents
    from podcast_scraper.db.artifacts_from_rows import gi_artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        ids = sorted(
            i["item_id"]
            for i in intents.catalog_items(conn, gi_content_types(), viewer=Viewer.ADMIN)
            if i["has_gi"]
        )
        docs = gi_artifacts_from_rows(conn, ids, viewer=Viewer.ADMIN)
    for item_id in ids:
        if item_id in docs:
            yield "gi", docs[item_id]


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    owner = read_hooks._owner
    if owner("graph_artifacts") is None:
        monkeypatch.setattr(
            read_hooks,
            "_owner",
            lambda name: _served_gi if name == "graph_artifacts" else owner(name),
        )
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    for namespace in (scoped_graph._FACTS_NS, scoped_graph._INPUTS_NS):
        perf_cache.clear(namespace)
    # Read-only from here: unsettled, every token read re-stamped the whole corpus on disk (about
    # 140 ms), and these tests read the catalog hundreds of times (2,000 stamps, 93 s locally).
    with corpus_rows_settled():
        yield APP_VALIDATION_CORPUS
    for namespace in (scoped_graph._FACTS_NS, scoped_graph._INPUTS_NS):
        perf_cache.clear(namespace)


def _served_articles_kg() -> Iterator[Dict[str, Any]]:
    from podcast_scraper.db import intents
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as conn:
        ids = sorted(
            i["item_id"]
            for i in intents.catalog_items(conn, ("news_article",), viewer=Viewer.PUBLIC)
        )
        built = kg_artifacts_from_rows(conn, ids)
    for item_id in ids:
        if item_id in built:
            yield built[item_id]


def _served_episodes_kg(root: Path) -> Iterator[Dict[str, Any]]:
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.server.catalog_cache import cached_catalog

    ids = [r.item_id for r in cached_catalog(root, viewer=Viewer.PUBLIC) if r.item_id is not None]
    with read_connection(corpus_ro_engine()) as conn:
        built = kg_artifacts_from_rows(conn, ids)
    yield from (built[i] for i in ids if i in built)


def _whole(root: Path) -> CorpusGraph:
    """The whole graph the scoped one is compared with: the episodes' KG, then the articles' (an
    entity is one entity whatever source names it, batch 3 item 3: the scoped graph reads both)."""
    identity_map, people, spellings = scoped_graph._scope_inputs(root)
    kg = itertools.chain(_served_episodes_kg(root), _served_articles_kg())
    return graph_of(
        kg,
        root,
        derive_speaker_links=True,
        reconcile_hosts=True,
        identity_map=identity_map,
        people=people,
        topic_spellings=spellings,
    )


def _subjects(whole: CorpusGraph, kind: str) -> List[str]:
    return sorted(nid for nid, node in whole._nodes.items() if node.type == kind)


def test_a_scoped_graph_answers_each_person_and_topic_as_the_whole_graph(rows: Path) -> None:
    whole = _whole(rows)
    people, topics = _subjects(whole, "person"), _subjects(whole, "topic")
    assert len(people) > 20 and len(topics) > 20
    for subject in people + topics:
        scoped, truncated = scoped_graph.scoped_corpus_graph(
            rows,
            viewer=Viewer.PUBLIC,
            entity_ids=[subject],
            max_items=10_000,
            derive_speaker_links=True,
            reconcile_hosts=True,
        )
        assert not truncated
        assert scoped.get_node(subject) is not None, subject
        _assert_as_whole(scoped, whole)
        for answer in PERSON_ANSWERS if subject in people else TOPIC_ANSWERS:
            assert answer(scoped, subject) == answer(whole, subject), (answer.__name__, subject)


def test_the_cap_keeps_the_newest_items_and_says_more_exist(rows: Path) -> None:
    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    def scope(topic: str, limit: int) -> Tuple[List[int], bool]:
        with read_connection(corpus_ro_engine()) as conn:
            return intents.scope_items(
                conn,
                entity_ids=[topic],
                content_types=gi_content_types(),
                limit=limit,
                viewer=Viewer.ADMIN,
            )

    scopes = {t: scope(t, 10_000)[0] for t in _subjects(_whole(rows), "topic")}
    widest = max(scopes, key=lambda t: len(scopes[t]))
    items = scopes[widest]
    assert len(items) >= 2

    capped, truncated = scoped_graph.scoped_corpus_graph(
        rows, viewer=Viewer.PUBLIC, entity_ids=[widest], max_items=1
    )
    full, exact = scoped_graph.scoped_corpus_graph(
        rows, viewer=Viewer.PUBLIC, entity_ids=[widest], max_items=len(items)
    )

    assert scope(widest, 1) == ([items[0]], True)
    assert truncated and not exact
    assert widest in capped._nodes and set(capped._nodes) < set(full._nodes)


def test_a_scoped_build_is_seven_statements_however_many_items(
    rows: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._small_intent_cap import at_the_real_cap

    # The statements counted are chunks of the real cap, which PODCAST_TEST_INTENT_CAP lowers.
    at_the_real_cap(monkeypatch)
    whole = _whole(rows)
    topics = _subjects(whole, "topic")
    sizes = {}
    for topic in topics:
        graph, _ = scoped_graph.scoped_corpus_graph(
            rows, viewer=Viewer.PUBLIC, entity_ids=[topic], reconcile_hosts=True
        )
        sizes[topic] = len([n for n in graph._nodes.values() if n.type == "episode"])
    one = min(topics, key=lambda t: sizes[t])
    many = max(topics, key=lambda t: sizes[t])
    assert sizes[one] < sizes[many]

    statements: List[str] = []

    def count(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
        statements.append(statement)

    counted = []
    with corpus_rows_settled(), catalog_cache.request_scope():
        # The token, read once per request, before the counted builds.
        catalog_cache.catalog_token()
        for topic in (one, many):
            event.listen(Engine, "before_cursor_execute", count)
            try:
                scoped_graph.scoped_corpus_graph(
                    rows, viewer=Viewer.PUBLIC, entity_ids=[topic], reconcile_hosts=True
                )
            finally:
                event.remove(Engine, "before_cursor_execute", count)
            counted.append(len(statements))
            statements.clear()
    # The scope, the KG's four, the GI's items and insights.
    assert counted == [7, 7]


def _scoped(rows: Path, **subject: Any) -> CorpusGraph:
    graph, truncated = scoped_graph.scoped_corpus_graph(
        rows,
        viewer=Viewer.PUBLIC,
        max_items=10_000,
        derive_speaker_links=True,
        reconcile_hosts=True,
        **subject,
    )
    assert not truncated
    _assert_as_whole(graph, _WHOLE[0])
    return graph


_WHOLE: List[CorpusGraph] = []


def _needs_insights(whole: CorpusGraph) -> None:
    """The insight rows are written by Common's insight stage; public alone imports none, and
    these subjects then have nothing to compare."""
    if not _subjects(whole, "insight"):
        pytest.skip("no insight rows: Common's insight stage is not installed")


def test_insight_episode_and_show_subjects_answer_as_the_whole_graph(rows: Path) -> None:
    whole = _whole(rows)
    _WHOLE[:] = [whole]
    _needs_insights(whole)
    insights = _subjects(whole, "insight")
    assert len(insights) > 20
    for insight in insights[::7]:
        one = _scoped(rows, insight_ids=[insight])
        assert rq.entities_in(one, insight) == rq.entities_in(whole, insight), insight
        assert rq.insight_detail(one, insight) == rq.insight_detail(whole, insight), insight
        two = _scoped(rows, insight_ids=[insight], second_hop="mentions")
        for k in (20, 10_000):
            assert rq.related_insights(two, insight, k=k) == rq.related_insights(
                whole, insight, k=k
            ), insight
    for episode in _subjects(whole, "episode"):
        natural = episode.partition("episode:")[2] or episode
        two = _scoped(rows, item_natural_ids=[natural], second_hop="mentions")
        for k in (20, 10_000):
            assert rq.episode_related_insights(two, episode, k=k) == rq.episode_related_insights(
                whole, episode, k=k
            ), episode
    shows = _subjects(whole, "podcast")
    assert shows
    for show in shows:
        one = _scoped(rows, source_ids=[show])
        assert rq.episodes_of(one, show) == rq.episodes_of(whole, show), show


def test_a_persons_co_speakers_answer_as_the_whole_graph(rows: Path) -> None:
    whole = _whole(rows)
    _WHOLE[:] = [whole]
    _needs_insights(whole)
    asked = 0
    for person in _subjects(whole, "person"):
        two = _scoped(rows, entity_ids=[person], second_hop="spoken_topics")
        for k in (20, 10_000):
            assert rq.co_speakers(two, person, k=k) == rq.co_speakers(whole, person, k=k), person
        asked += bool(rq.co_speakers(whole, person))
    assert asked > 5


def test_visible_sources_are_the_shows_with_an_item_the_viewer_may_see(rows: Path) -> None:
    from sqlalchemy import select

    from podcast_scraper.db import intents
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.schema import content_items as ci

    def shows(*where: Any) -> frozenset[int]:
        statement = select(ci.c.source_id).distinct().where(ci.c.served == 1, *where)
        return frozenset(int(s) for s in conn.execute(statement).scalars() if s is not None)

    with read_connection(corpus_ro_engine()) as conn:
        admin = intents.visible_sources(conn, viewer=Viewer.ADMIN)
        public = intents.visible_sources(conn, viewer=Viewer.PUBLIC)
        assert admin == shows()
        assert public == shows(ci.c.audience == "public")
    assert public and public <= admin
