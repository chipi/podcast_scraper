"""Served from rows, a scoped graph answers its subject as the whole graph does (plan row 49, item 1).

The oracle is ``CorpusGraph.build`` over every served item of the app-validation corpus, with the GI
layer read by Common's ``graph_artifacts`` hook when Common is installed, else read from rows as
that hook reads it (``gi_artifacts_from_rows`` over the served items with GI), and the same
identity map, display and topic spellings. For each person
and topic of that graph, ``scoped_corpus_graph`` over the items naming it, under the cap, must give
the same nodes and the same relational answers about it. A scope's build is a fixed number of
statements however many items it holds."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine

from podcast_scraper import perf_cache, read_hooks
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.search import relational_queries as rq, scoped_graph
from podcast_scraper.search.corpus_graph import CorpusGraph
from podcast_scraper.server import catalog_cache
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
            for i in intents.catalog_items(conn, intents.GI_CONTENT_TYPES)
            if i["has_gi"]
        )
        docs = gi_artifacts_from_rows(conn, ids)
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
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    for namespace in (scoped_graph._FACTS_NS, scoped_graph._INPUTS_NS):
        perf_cache.clear(namespace)
    yield APP_VALIDATION_CORPUS
    for namespace in (scoped_graph._FACTS_NS, scoped_graph._INPUTS_NS):
        perf_cache.clear(namespace)


def _whole(root: Path) -> CorpusGraph:
    identity_map, people, spellings = scoped_graph._scope_inputs(root)
    return CorpusGraph.build(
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
            return intents.entity_scope_items(
                conn, [topic], content_types=intents.GI_CONTENT_TYPES, limit=limit
            )

    scopes = {t: scope(t, 10_000)[0] for t in _subjects(_whole(rows), "topic")}
    widest = max(scopes, key=lambda t: len(scopes[t]))
    items = scopes[widest]
    assert len(items) >= 2

    capped, truncated = scoped_graph.scoped_corpus_graph(rows, entity_ids=[widest], max_items=1)
    full, exact = scoped_graph.scoped_corpus_graph(rows, entity_ids=[widest], max_items=len(items))

    assert scope(widest, 1) == ([items[0]], True)
    assert truncated and not exact
    assert widest in capped._nodes and set(capped._nodes) < set(full._nodes)


def test_a_scoped_build_is_seven_statements_however_many_items(rows: Path) -> None:
    from tests._corpus_rows import corpus_rows_settled

    whole = _whole(rows)
    topics = _subjects(whole, "topic")
    sizes = {}
    for topic in topics:
        graph, _ = scoped_graph.scoped_corpus_graph(rows, entity_ids=[topic], reconcile_hosts=True)
        sizes[topic] = len([n for n in graph._nodes.values() if n.type == "episode"])
    one = min(topics, key=lambda t: sizes[t])
    many = max(topics, key=lambda t: sizes[t])
    assert sizes[one] < sizes[many]

    statements: List[str] = []

    def count(conn: Any, cursor: Any, statement: str, *args: Any) -> None:
        statements.append(statement)

    counted = []
    with corpus_rows_settled():
        # The token, read once per hold (catalog_cache.TOKEN_HOLD_S), before the counted builds.
        catalog_cache.catalog_token()
        for topic in (one, many):
            event.listen(Engine, "before_cursor_execute", count)
            try:
                scoped_graph.scoped_corpus_graph(rows, entity_ids=[topic], reconcile_hosts=True)
            finally:
                event.remove(Engine, "before_cursor_execute", count)
            counted.append(len(statements))
            statements.clear()
    # The scope, the KG's four, the GI's items and insights.
    assert counted == [7, 7]
