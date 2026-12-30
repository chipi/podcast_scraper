"""The graph engine's walk core (db.graph, ADR-183): presets over fixture rows, their statement
counts, merged entities, what is never served, and the transaction they run in."""

from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Optional

import pytest
from sqlalchemy import create_engine, delete, event, insert, select, Table, text, update
from sqlalchemy.engine import Connection

from podcast_scraper.db import graph, projections
from podcast_scraper.db.corpus_entities import entity_row
from podcast_scraper.db.schema import (
    cluster_builds,
    cluster_ids,
    cluster_links,
    cluster_members,
    clusters,
    content_items,
    documents,
    entities,
    evidence,
    insight_attribution,
    insight_mentions,
    insight_support,
    insights,
    item_entities,
    person_roles,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from tests._database import worker_database_url

pytestmark = pytest.mark.integration

T0 = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def conn() -> Iterator[Connection]:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


@contextlib.contextmanager
def _statements(connection: Connection) -> Iterator[list[str]]:
    seen: list[str] = []

    def count(_c: Any, _cursor: Any, statement: str, *_rest: Any) -> None:
        if not statement.lstrip().upper().startswith("SET "):
            seen.append(statement)

    event.listen(connection, "before_cursor_execute", count)
    try:
        yield seen
    finally:
        event.remove(connection, "before_cursor_execute", count)


def _one(conn: Connection, table: Table, **values: object) -> int:
    key = next(iter(table.primary_key.columns))
    found: int = conn.execute(insert(table).values(values).returning(key)).scalar_one()
    return found


class Corpus:
    """One podcast published by an organisation, three items (the third not served), a topic
    written under two ids and merged, two people, insights on served and superseded documents."""

    def __init__(self, conn: Connection) -> None:
        self.conn = conn
        self.e: dict[str, int] = {}
        #: Insight id -> its placeholder quote, until :meth:`quote` gives it a real one.
        self.placeholder: dict[int, int] = {}
        for natural_id in ("topic:ai", "person:ann", "person:bob", "org:acme", "topic:other"):
            self.entity(natural_id)
        self.e["topic:ai-2"] = _one(
            conn,
            entities,
            natural_id="topic:ai-2",
            type="topic",
            label="AI again",
            normalized_label="ai again",
            canonical_id=self.e["topic:ai"],
        )
        self.source = _one(
            conn,
            sources,
            natural_id="podcast:s",
            content_type="podcast_episode",
            title="The Show",
            publisher_id=self.e["org:acme"],
        )
        self.items = {
            "1": self.item("1", T0 - timedelta(days=1)),
            "2": self.item("2", T0 - timedelta(days=2)),
            "3": self.item("3", T0 - timedelta(days=3), served=0),
            "old": self.item("old", T0 - timedelta(days=60)),
        }
        i1, stale = self.items["1"]
        d1 = _one(
            conn,
            documents,
            item_id=i1,
            kind="transcript",
            variant="cleaned",
            version=2,
            supersedes_id=stale,
        )
        self.items["1"] = (i1, d1)
        self.stale = (i1, stale)
        i2, _ = self.items["2"]
        i3, _ = self.items["3"]
        self.mention(i1, "topic:ai")
        self.mention(i2, "topic:ai-2")
        self.mention(i1, "person:ann")
        self.mention(i3, "topic:ai")
        for item, person, role in (
            (i1, "person:bob", "host"),
            (i2, "person:bob", "guest"),
            (i1, "person:ann", "mentioned"),
        ):
            conn.execute(
                insert(person_roles).values(item_id=item, person_id=self.e[person], role=role)
            )
        self.n1 = self.insight("n1", self.items["1"], 0, about=["topic:ai"])
        self.n2 = self.insight("n2", self.items["1"], 1, people=["person:ann"])
        self.n3 = self.insight("n3", self.items["2"], 0, about=["topic:ai-2"])
        self.n4 = self.insight("n4", (i1, stale), 2, about=["topic:ai"])
        self.n5 = self.insight("n5", self.items["2"], 1, about=["topic:ai"], visible=False)
        self.q1 = _one(
            conn,
            evidence,
            natural_id="quote:1",
            item_id=i1,
            document_id=d1,
            speaker_id=self.e["person:bob"],
            start_seq=0,
            start_offset=0,
            end_seq=0,
            end_offset=1,
            text="q",
        )
        conn.execute(insert(insight_support).values(insight_id=self.n1, evidence_id=self.q1, ord=0))
        conn.execute(
            delete(evidence).where(evidence.c.evidence_id == self.placeholder.pop(self.n1))
        )
        conn.execute(
            insert(insight_attribution).values(
                insight_id=self.n1, person_id=self.e["person:bob"], item_id=i1
            )
        )

    def entity(self, natural_id: str) -> int:
        kind = natural_id.split(":", 1)[0]
        label = natural_id.title()
        # The flags the importers set at insert, from the same predicates.
        written = entity_row(natural_id, label)
        self.e[natural_id] = _one(
            self.conn,
            entities,
            natural_id=natural_id,
            type=kind,
            label=label,
            normalized_label=natural_id,
            placeholder=written["placeholder"],
            filler=written["filler"],
        )
        return self.e[natural_id]

    def item(self, n: str, published: datetime, served: int = 1) -> tuple[int, int]:
        item = _one(
            self.conn,
            content_items,
            natural_id=f"episode:{n}",
            slug=f"slug-{n}",
            source_id=self.source,
            external_item_id=f"ext-{n}",
            content_type="podcast_episode",
            title=f"Episode {n}",
            published_at=published,
            served=served,
            unusable=not served,
            audience="public",
        )
        document = _one(self.conn, documents, item_id=item, kind="transcript", variant="cleaned")
        self._published = getattr(self, "_published", {})
        self._published[item] = published
        return item, document

    def mention(self, item: int, natural_id: str) -> None:
        self.conn.execute(
            insert(item_entities).values(
                item_id=item,
                entity_id=self.e[natural_id],
                role="mentions",
                published_at=self._published[item],
                content_type="podcast",
            )
        )

    def insight(
        self,
        natural_id: str,
        doc: tuple[int, int],
        rank: int,
        *,
        about: Optional[list[str]] = None,
        people: Optional[list[str]] = None,
        visible: bool = True,
        quoted: bool = True,
    ) -> int:
        """A grounded insight; ``quoted`` gives it a speakerless placeholder quote, since an
        insight is served only with a supporting quote (plan row 22). Its first :meth:`quote`
        replaces the placeholder."""
        item, document = doc
        insight = _one(
            self.conn,
            insights,
            natural_id=f"insight:{natural_id}",
            item_id=item,
            document_id=document,
            insight_type="claim",
            rank=rank,
            routing_tag="surface",
            text_origin="authored",
            text=f"Insight {natural_id}",
            visible=visible,
            grounded=True,
        )
        if quoted:
            support = _one(
                self.conn,
                evidence,
                natural_id=f"quote:{natural_id}-support",
                item_id=item,
                document_id=document,
                start_seq=0,
                start_offset=0,
                end_seq=0,
                end_offset=1,
                text="s",
            )
            self.conn.execute(
                insert(insight_support).values(insight_id=insight, evidence_id=support, ord=0)
            )
            self.placeholder[insight] = support
        for kind, names in (("ABOUT", about or []), ("MENTIONS_PERSON", people or [])):
            for name in names:
                self.conn.execute(
                    insert(insight_mentions).values(
                        insight_id=insight,
                        entity_id=self.e[name],
                        kind=kind,
                        item_id=item,
                        rank=rank,
                    )
                )
        return insight

    def tag(self, insight: int, natural_id: str, kind: str) -> None:
        """One more ``insight_mentions`` row for ``insight``, of any kind."""
        item, rank = self.conn.execute(
            text("SELECT item_id, rank FROM corpus.insights WHERE insight_id = :i"), {"i": insight}
        ).one()
        self.conn.execute(
            insert(insight_mentions).values(
                insight_id=insight, entity_id=self.e[natural_id], kind=kind, item_id=item, rank=rank
            )
        )

    def stated(self, insight: int, person: str) -> None:
        item = self.conn.execute(
            text("SELECT item_id FROM corpus.insights WHERE insight_id = :i"), {"i": insight}
        ).scalar_one()
        self.conn.execute(
            insert(insight_attribution).values(
                insight_id=insight, person_id=self.e[person], item_id=item
            )
        )

    def quote(self, doc: tuple[int, int], speaker: str, support: int, n: str) -> int:
        item, document = doc
        quote = _one(
            self.conn,
            evidence,
            natural_id=f"quote:{n}",
            item_id=item,
            document_id=document,
            speaker_id=self.e[speaker],
            start_seq=0,
            start_offset=0,
            end_seq=0,
            end_offset=1,
            text="q",
        )
        self.conn.execute(
            insert(insight_support).values(insight_id=support, evidence_id=quote, ord=1)
        )
        own = self.conn.execute(
            select(insights.c.document_id).where(insights.c.insight_id == support)
        ).scalar_one()
        placeholder = self.placeholder.pop(support, None) if own == document else None
        if placeholder is not None:
            self.conn.execute(delete(evidence).where(evidence.c.evidence_id == placeholder))
        return quote


def _ids(slice_: dict[str, Any]) -> set[str]:
    return {n["id"] for n in slice_["nodes"]}


def _revision(conn: Connection) -> int:
    """The stored revision, read before a graph read and again after it (which leaves it
    as it was): the harness never resets it (``tests/_database.py``), so it is whatever the
    tests before this one on the worker left, not 0."""
    revision: int = conn.execute(
        text("SELECT revision FROM corpus.corpus_revision WHERE id = 1")
    ).scalar_one()
    return revision


def _edges(slice_: dict[str, Any]) -> set[tuple[str, str, str]]:
    return {(e["type"], e["from"], e["to"]) for e in slice_["edges"]}


def test_slice_items_returns_the_items_graph_in_seven_statements(conn: Connection) -> None:
    Corpus(conn)
    before = _revision(conn)
    with _statements(conn) as seen:
        got = graph.slice_items(conn, ["episode:1", "episode:3", "episode:x"], viewer=Viewer.ADMIN)
    # 1 (revision and seeds) + 2 steps + nodes, items, induced edges, groups: ADR-183's 1 + 2 + 4.
    assert len(seen) == 7
    assert got["format"] == "graph-slice/1"
    assert got["corpus_revision"] == before == _revision(conn)
    assert got["unknown_seeds"] == ["episode:3", "episode:x"]
    assert _ids(got) == {
        "episode:1",
        "podcast:s",
        "topic:ai",
        "person:ann",
        "person:bob",
        "insight:n1",
        "insight:n2",
    }
    assert ("HAS_ITEM", "podcast:s", "episode:1") in _edges(got)
    assert ("MENTIONS", "topic:ai", "episode:1") in _edges(got)
    assert ("PARTICIPATES_IN", "person:bob", "episode:1") in _edges(got)
    assert ("HAS_INSIGHT", "episode:1", "insight:n1") in _edges(got)
    assert ("ABOUT", "insight:n1", "topic:ai") in _edges(got)
    assert ("MENTIONS_PERSON", "insight:n2", "person:ann") in _edges(got)
    assert ("STATED_BY", "insight:n1", "person:bob") in _edges(got)
    # ann is only "mentioned" in person_roles: a mention, not a participant.
    assert ("PARTICIPATES_IN", "person:ann", "episode:1") not in _edges(got)
    assert [i["item_id"] for i in got["items"]] == ["episode:1"]
    assert got["items"][0]["published_at"] == "2026-11-19T12:00:00Z"
    owned = {n["id"]: n.get("item_id") for n in got["nodes"]}
    assert owned["insight:n1"] == "episode:1" and owned["topic:ai"] is None
    assert got["truncated"]["reasons"] == []


def test_a_superseded_or_hidden_insight_and_an_unserved_item_are_never_served(
    conn: Connection,
) -> None:
    Corpus(conn)
    got = graph.slice_items(conn, ["episode:1", "episode:2"], viewer=Viewer.ADMIN)
    assert "insight:n4" not in _ids(got)
    assert "insight:n5" not in _ids(got)
    near = graph.slice_neighbourhood(conn, "topic:ai", "node.items", viewer=Viewer.ADMIN)
    assert "episode:3" not in _ids(near)


def test_a_merged_entity_is_one_node_under_its_canonical_id(conn: Connection) -> None:
    Corpus(conn)
    got = graph.slice_items(conn, ["episode:1", "episode:2"], viewer=Viewer.ADMIN)
    assert "topic:ai-2" not in _ids(got)
    assert ("MENTIONS", "topic:ai", "episode:2") in _edges(got)
    assert ("ABOUT", "insight:n3", "topic:ai") in _edges(got)
    by_member = graph.slice_neighbourhood(conn, "topic:ai-2", "node.items", viewer=Viewer.ADMIN)
    assert by_member["nodes"][0]["id"] == "topic:ai"


def test_node_items_walks_every_branch_and_joins_seed_and_item_by_path_count(
    conn: Connection,
) -> None:
    Corpus(conn)
    with _statements(conn) as seen:
        got = graph.slice_neighbourhood(conn, "topic:ai", "node.items", viewer=Viewer.ADMIN)
    # 1 (revision and seed) + 2 levels (the longest branch) + nodes, items, induced edges, groups.
    assert len(seen) == 7
    assert _ids(got) == {"topic:ai", "episode:1", "episode:2"}
    weights = {(e["from"], e["to"]): e["weight"] for e in got["edges"] if e["type"] == "node.items"}
    # episode:1 by MENTIONS and by n1's ABOUT; episode:2 by ai-2's MENTIONS and n3's ABOUT.
    assert weights == {("topic:ai", "episode:1"): 2, ("topic:ai", "episode:2"): 2}
    assert ("MENTIONS", "topic:ai", "episode:1") in _edges(got)
    assert got["edges"][0]["weight"] == 2


def test_node_items_for_a_person_reaches_items_through_quotes_and_roles(conn: Connection) -> None:
    Corpus(conn)
    with _statements(conn) as seen:
        got = graph.slice_neighbourhood(conn, "person:bob", "node.items", viewer=Viewer.ADMIN)
    assert len(seen) == 1 + 3 + 4
    assert _ids(got) == {"person:bob", "episode:1", "episode:2"}


def test_person_topics_reads_entity_types_for_the_kept_ends(conn: Connection) -> None:
    Corpus(conn)
    with _statements(conn) as seen:
        got = graph.slice_neighbourhood(conn, "person:bob", "person.topics", viewer=Viewer.ADMIN)
    # 1 + 2 levels + the reached entities' types + 4.
    assert len(seen) == 1 + 2 + 1 + 4
    assert _ids(got) == {"person:bob", "topic:ai"}
    assert [i["item_id"] for i in got["items"]] == ["episode:1"]


def test_an_unknown_seed_is_not_an_error_and_an_unknown_path_is(conn: Connection) -> None:
    Corpus(conn)
    got = graph.slice_neighbourhood(conn, "topic:none", "node.items", viewer=Viewer.ADMIN)
    assert got["unknown_seeds"] == ["topic:none"] and got["nodes"] == []
    with pytest.raises(graph.UnknownPath):
        graph.slice_neighbourhood(conn, "topic:ai", "node.nowhere", viewer=Viewer.ADMIN)
    with pytest.raises(graph.UnknownPath):
        graph.slice_neighbourhood(conn, "topic:ai", "person.topics", viewer=Viewer.ADMIN)


def test_slice_recent_widens_its_window_until_enough_items_match(conn: Connection) -> None:
    Corpus(conn)
    with _statements(conn) as seen:
        got = graph.slice_recent(conn, window="7d", min_items=3, now=T0, viewer=Viewer.ADMIN)
    assert len(seen) == 7
    assert got["applied_window"] == "90d"
    assert [i["item_id"] for i in got["items"]] == ["episode:1", "episode:2", "episode:old"]
    narrow = graph.slice_recent(conn, window="7d", min_items=2, now=T0, viewer=Viewer.ADMIN)
    assert narrow["applied_window"] == "7d"
    assert [i["item_id"] for i in narrow["items"]] == ["episode:1", "episode:2"]


def test_the_budget_admits_items_first_then_round_robin_and_says_it_cut(conn: Connection) -> None:
    Corpus(conn)
    got = graph.slice_items(conn, ["episode:1", "episode:2"], budget=4, viewer=Viewer.ADMIN)
    ids = _ids(got)
    assert {"episode:1", "episode:2"} <= ids and len(ids) <= 4
    assert got["truncated"]["reasons"] == ["budget"]
    assert got["truncated"]["nodes_left"] > 0


def test_a_cut_path_walk_lists_only_the_items_of_the_nodes_it_returns(conn: Connection) -> None:
    Corpus(conn)
    got = graph.slice_neighbourhood(conn, "topic:ai", "node.items", budget=2, viewer=Viewer.ADMIN)
    returned = {n["id"] for n in got["nodes"] if n["type"] == "ContentItem"}
    assert len(returned) == 1
    assert {i["item_id"] for i in got["items"]} == returned
    assert got["truncated"]["reasons"] == ["budget"] and got["truncated"]["nodes_left"] == 1


def test_the_edge_budget_cuts_the_lightest_edges_and_says_so(conn: Connection) -> None:
    Corpus(conn)
    got = graph.slice_neighbourhood(
        conn, "topic:ai", "node.items", edge_budget=2, viewer=Viewer.ADMIN
    )
    assert len(got["edges"]) == 2
    assert {e["type"] for e in got["edges"]} == {"node.items"}
    assert "edge_budget" in got["truncated"]["reasons"]


def test_a_hub_past_the_fanout_cap_is_named(conn: Connection) -> None:
    c = Corpus(conn)
    for n in range(graph.FANOUT + 1):
        item, _ = c.item(f"hub{n}", T0 - timedelta(hours=n))
        c.mention(item, "topic:other")
    got = graph.slice_neighbourhood(
        conn, "topic:other", "node.items", budget=3000, viewer=Viewer.ADMIN
    )
    assert "fanout" in got["truncated"]["reasons"]
    assert got["truncated"]["fanout_capped"] == ["topic:other"]
    assert len([n for n in got["nodes"] if n["type"] == "ContentItem"]) == graph.FANOUT


def test_bounds_are_refused(conn: Connection) -> None:
    with pytest.raises(ValueError):
        graph.slice_items(
            conn, [f"episode:{n}" for n in range(graph.MAX_ITEM_SEEDS + 1)], viewer=Viewer.ADMIN
        )
    with pytest.raises(ValueError):
        graph.slice_items(conn, ["episode:1"], budget=graph.MAX_BUDGET + 1, viewer=Viewer.ADMIN)
    with pytest.raises(ValueError):
        graph.slice_recent(conn, window="1d", viewer=Viewer.ADMIN)


def test_read_slice_is_read_only_repeatable_read_and_times_out() -> None:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    try:
        level = graph.read_slice(
            engine,
            lambda c: (
                c.execute(text("SHOW transaction_isolation")).scalar_one(),
                c.execute(text("SHOW transaction_read_only")).scalar_one(),
                c.execute(text("SHOW statement_timeout")).scalar_one(),
            ),
            timeout_ms=1234,
        )
        assert level == ("repeatable read", "on", "1234ms")
        with pytest.raises(graph.GraphTimeout):
            graph.read_slice(engine, lambda c: c.execute(text("SELECT pg_sleep(1)")), timeout_ms=50)
        with engine.connect() as after:
            assert after.execute(text("SHOW statement_timeout")).scalar_one() != "50ms"
    finally:
        engine.dispose()


def _weights(slice_: dict[str, Any], path: str) -> dict[str, int]:
    return {e["to"]: e["weight"] for e in slice_["edges"] if e["type"] == path}


def test_an_unserved_or_withheld_items_rows_reach_no_walk(conn: Connection) -> None:
    c = Corpus(conn)
    hidden = c.insight("n6", c.items["3"], 0, about=["topic:ai"])
    c.stated(hidden, "person:ann")
    withheld, _ = c.item("w", T0 - timedelta(hours=1))
    conn.execute(
        content_items.update()
        .where(content_items.c.item_id == withheld)
        .values(withheld=True, served=0)
    )
    c.mention(withheld, "topic:ai")
    topics = graph.slice_neighbourhood(conn, "person:ann", "person.topics", viewer=Viewer.ADMIN)
    assert _ids(topics) == {"person:ann"} and topics["items"] == []
    people = graph.slice_neighbourhood(conn, "topic:ai", "topic.people", viewer=Viewer.ADMIN)
    assert "person:ann" not in _ids(people)
    assert "episode:3" not in {i["item_id"] for i in people["items"]}
    items = graph.slice_neighbourhood(conn, "topic:ai", "node.items", viewer=Viewer.ADMIN)
    assert _ids(items) == {"topic:ai", "episode:1", "episode:2"}
    assert graph.slice_items(conn, ["episode:w"], viewer=Viewer.ADMIN)["unknown_seeds"] == [
        "episode:w"
    ]


def test_a_cut_keeps_the_node_with_more_paths_then_the_newer_row(conn: Connection) -> None:
    Corpus(conn)
    got = graph.slice_neighbourhood(conn, "topic:ai", "node.items", budget=2, viewer=Viewer.ADMIN)
    # episode:1 and episode:2 both have 2 paths; episode:2's row is the newer (higher key).
    assert {n["id"] for n in got["nodes"] if n["type"] == "ContentItem"} == {"episode:2"}


def test_item_slices_say_when_the_budget_cut_items(conn: Connection) -> None:
    Corpus(conn)
    got = graph.slice_items(conn, ["episode:1", "episode:2"], budget=1, viewer=Viewer.ADMIN)
    assert _ids(got) == {"episode:1"}
    assert got["truncated"]["reasons"] == ["budget"] and got["truncated"]["items_left"] == 1
    recent = graph.slice_recent(
        conn, window="all", min_items=1, budget=2, now=T0, viewer=Viewer.ADMIN
    )
    assert [i["item_id"] for i in recent["items"]] == ["episode:1", "episode:2"]
    assert "budget" in recent["truncated"]["reasons"]


def test_a_quote_on_a_superseded_document_is_not_walked(conn: Connection) -> None:
    c = Corpus(conn)
    c.quote(c.stale, "person:ann", c.n2, "stale")
    got = graph.slice_neighbourhood(conn, "person:ann", "node.items", viewer=Viewer.ADMIN)
    # ann reaches episode:1 by MENTIONS and by n2's MENTIONS_PERSON, not by the stale quote.
    assert _weights(got, "node.items") == {"episode:1": 2}


def test_a_person_reaches_items_by_role_and_by_quote_and_a_second_role_is_one_edge(
    conn: Connection,
) -> None:
    c = Corpus(conn)
    i1, _ = c.items["1"]
    conn.execute(insert(person_roles).values(item_id=i1, person_id=c.e["person:bob"], role="guest"))
    got = graph.slice_neighbourhood(conn, "person:bob", "node.items", viewer=Viewer.ADMIN)
    # episode:1: PARTICIPATES_IN once (host and guest are one edge), and q1 -> n1 -> episode:1.
    assert _weights(got, "node.items") == {"episode:1": 2, "episode:2": 1}
    roles = [e for e in got["edges"] if e["type"] == "PARTICIPATES_IN" and e["to"] == "episode:1"]
    assert len(roles) == 1


def test_the_insight_paths_between_people_topics_and_organisations(conn: Connection) -> None:
    c = Corpus(conn)
    c.tag(c.n1, "org:acme", "MENTIONS_ORG")
    c.stated(c.n3, "person:ann")
    c.entity("object:mic")
    c.tag(c.n3, "object:mic", "MENTIONS_OBJECT")
    assert _ids(
        graph.slice_neighbourhood(conn, "topic:ai", "topic.people", viewer=Viewer.ADMIN)
    ) == {
        "topic:ai",
        "person:bob",
        "person:ann",
    }
    assert _ids(
        graph.slice_neighbourhood(conn, "topic:ai", "topic.entities", viewer=Viewer.ADMIN)
    ) == {
        "topic:ai",
        "org:acme",
    }
    assert _ids(graph.slice_neighbourhood(conn, "org:acme", "org.topics", viewer=Viewer.ADMIN)) == {
        "org:acme",
        "topic:ai",
    }
    assert _ids(
        graph.slice_neighbourhood(conn, "person:bob", "person.co_speakers", viewer=Viewer.ADMIN)
    ) == {
        "person:bob",
        "person:ann",
    }
    objects = graph.slice_neighbourhood(conn, "object:mic", "node.items", viewer=Viewer.ADMIN)
    assert _ids(objects) == {"object:mic", "episode:2"}


def _both_members_mention(c: Corpus, n: int) -> set[str]:
    """``n`` items each mentioned by both members of the merged topic:ai."""
    shared = set()
    for k in range(n):
        # Oldest first: the newest have the highest ids, so the cap's order is tested.
        item, _ = c.item(f"both{k}", T0 - timedelta(minutes=n - k))
        c.mention(item, "topic:ai")
        c.mention(item, "topic:ai-2")
        shared.add(f"episode:both{k}")
    return shared


def test_an_item_two_merged_members_share_takes_one_fanout_slot(conn: Connection) -> None:
    """Plan row 12: the cap counts distinct edges, so a merged hub shows FANOUT distinct items,
    not fewer because its members repeat one (org:anthropic, 199 of 200 on the drill)."""
    c = Corpus(conn)
    shared = _both_members_mention(c, graph.FANOUT + 1)
    got = graph.slice_neighbourhood(
        conn, "topic:ai", "node.items", budget=3000, viewer=Viewer.ADMIN
    )
    assert got["truncated"]["fanout_capped"] == ["topic:ai"]
    # topic:ai's insights reach items 1 and 2 by another path; the mentions fill the cap
    # with the newest, so the one left out is the oldest.
    assert shared - _ids(got) == {"episode:both0"}


def test_a_merged_entity_under_the_cap_in_distinct_items_is_not_capped(conn: Connection) -> None:
    c = Corpus(conn)
    shared = _both_members_mention(c, graph.FANOUT - 50)
    got = graph.slice_neighbourhood(
        conn, "topic:ai", "node.items", budget=3000, viewer=Viewer.ADMIN
    )
    assert got["truncated"]["fanout_capped"] == []
    assert shared <= _ids(got)


def test_a_step_from_several_entities_gives_each_only_its_own_edges(conn: Connection) -> None:
    """The per-member merge runs per frontier node: one entity's items are never another's."""
    c = Corpus(conn)
    i1, _ = c.items["1"]
    i2, _ = c.items["2"]
    hits, capped = graph._step(
        conn, [("MENTIONS", "out", [c.e["topic:ai"], c.e["person:ann"]])], Viewer.ADMIN
    )
    got = {(h.frm[1], h.dst[1]) for _, h in hits}
    assert got == {(c.e["topic:ai"], i1), (c.e["topic:ai"], i2), (c.e["person:ann"], i1)}
    assert capped == set()


def test_exactly_fanout_edges_is_not_capped(conn: Connection) -> None:
    c = Corpus(conn)
    for n in range(graph.FANOUT):
        item, _ = c.item(f"edge{n}", T0 - timedelta(hours=n))
        c.mention(item, "topic:other")
    got = graph.slice_neighbourhood(
        conn, "topic:other", "node.items", budget=3000, viewer=Viewer.ADMIN
    )
    assert got["truncated"]["reasons"] == [] and got["truncated"]["fanout_capped"] == []
    assert len([n for n in got["nodes"] if n["type"] == "ContentItem"]) == graph.FANOUT


def test_with_counts_reads_item_counts_from_the_published_build_in_one_statement(
    conn: Connection,
) -> None:
    Corpus(conn)
    plain = graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)
    assert plain["graph_build_id"] is None
    assert all("item_count" not in n for n in plain["nodes"])
    unbuilt = graph.slice_items(conn, ["episode:1"], with_=["counts"], viewer=Viewer.ADMIN)
    assert all("item_count" not in n for n in unbuilt["nodes"])
    built = projections.build_in(conn)
    with _statements(conn) as seen:
        got = graph.slice_items(conn, ["episode:1"], with_=["counts"], viewer=Viewer.ADMIN)
    # 7 as without counts, plus the one counts statement.
    assert len(seen) == 8
    assert got["graph_build_id"] == built.build_id
    assert got["params"]["with"] == ["counts"]
    counts = {n["id"]: n.get("item_count") for n in got["nodes"]}
    # topic:ai is on items 1 and 2 under its canonical id; bob is on items only by role, which
    # entity_item_counts does not count; nodes that are not entities carry no item_count.
    assert counts["topic:ai"] == 2 and counts["person:ann"] == 1 and counts["person:bob"] == 0
    assert counts["episode:1"] is None and counts["insight:n1"] is None
    with pytest.raises(ValueError):
        graph.slice_items(conn, ["episode:1"], with_=["groups"], viewer=Viewer.ADMIN)


def test_nodes_carry_their_groups_and_the_slice_a_catalogue_with_their_parents(
    conn: Connection,
) -> None:
    c = Corpus(conn)

    def group(build: int, kind: str, natural_id: str, parent: Optional[int] = None) -> int:
        cluster = _one(conn, cluster_ids, kind=kind, natural_id=natural_id)
        conn.execute(
            insert(clusters).values(
                position=0,
                build_id=build,
                cluster_id=cluster,
                kind=kind,
                label=natural_id.upper(),
                parent_id=parent,
            )
        )
        return cluster

    def member(build: int, cluster: int, **key: int) -> None:
        conn.execute(insert(cluster_members).values(build_id=build, cluster_id=cluster, **key))

    old = _one(conn, cluster_builds, rule_version="test/1", state="retired")
    member(old, group(old, "theme", "tc:old"), entity_id=c.e["topic:ai"])
    build = _one(conn, cluster_builds, rule_version="test/1", state="published")
    sup = group(build, "super_theme", "sth:x")
    # A member of topic:ai's merged row puts its canonical node in the storyline.
    member(build, group(build, "storyline", "thc:s", parent=sup), entity_id=c.e["topic:ai-2"])
    member(build, group(build, "insight", "ic:i"), insight_id=c.n1)
    member(build, group(build, "theme", "tc:quiet"), entity_id=c.e["topic:other"])
    with _statements(conn) as seen:
        got = graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)
    assert len(seen) == 7
    groups = {n["id"]: n["groups"] for n in got["nodes"]}
    assert groups["topic:ai"] == ["thc:s"]
    assert groups["insight:n1"] == ["ic:i"]
    assert groups["person:ann"] == [] and groups["episode:1"] == []
    # The parent comes with its storyline; a group no node is in, and the retired build, do not.
    assert got["groups"] == [
        {"id": "ic:i", "kind": "insight", "label": "IC:I", "parent_id": None},
        {"id": "sth:x", "kind": "super_theme", "label": "STH:X", "parent_id": None},
        {"id": "thc:s", "kind": "storyline", "label": "THC:S", "parent_id": "sth:x"},
    ]
    # IN_GROUP: the topic to its storyline, the storyline to its super-theme; an insight's
    # cluster is in its node's groups, not an edge (decision 10: a topic or group to a group).
    in_group = [e for e in got["edges"] if e["type"] == "IN_GROUP"]
    assert sorted((e["from"], e["to"]) for e in in_group) == [
        ("thc:s", "sth:x"),
        ("topic:ai", "thc:s"),
    ]
    assert all(e["class"] == "structural" and "item_id" not in e for e in in_group)


def test_a_slice_with_no_entity_or_insight_node_sends_no_groups_statement(
    conn: Connection,
) -> None:
    # Decision 9's counts are an upper bound fixed by the preset: a read whose input is empty
    # sends nothing. An item with no KG or GI rows reaches only its source, so the tail is
    # nodes, items and induced edges, without groups: 3, not 4.
    c = Corpus(conn)
    c.item("bare", T0)
    with _statements(conn) as seen:
        got = graph.slice_items(conn, ["episode:bare"], viewer=Viewer.ADMIN)
    assert _ids(got) == {"episode:bare", "podcast:s"}
    assert got["groups"] == []
    # 1 (revision and seeds) + 1 item step (the insight step has no frontier) + 3.
    assert len(seen) == 1 + 1 + 3


def test_with_no_published_cluster_build_nodes_are_in_no_group(conn: Connection) -> None:
    c = Corpus(conn)
    old = _one(conn, cluster_builds, rule_version="test/1", state="retired")
    cluster = _one(conn, cluster_ids, kind="theme", natural_id="tc:old")
    conn.execute(
        insert(clusters).values(
            position=0, build_id=old, cluster_id=cluster, kind="theme", label="x"
        )
    )
    conn.execute(
        insert(cluster_members).values(build_id=old, cluster_id=cluster, entity_id=c.e["topic:ai"])
    )
    got = graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)
    assert all(n["groups"] == [] for n in got["nodes"]) and got["groups"] == []


def _groups_build(c: Corpus) -> dict[str, int]:
    conn = c.conn
    build = _one(conn, cluster_builds, rule_version="test/1", state="published")
    made: dict[str, int] = {}

    def group(kind: str, natural_id: str, parent: Optional[str] = None) -> int:
        cluster = _one(conn, cluster_ids, kind=kind, natural_id=natural_id)
        conn.execute(
            insert(clusters).values(
                position=0,
                build_id=build,
                cluster_id=cluster,
                kind=kind,
                label=natural_id,
                parent_id=made[parent] if parent else None,
            )
        )
        made[natural_id] = cluster
        return cluster

    def member(natural_id: str, **key: int) -> None:
        conn.execute(
            insert(cluster_members).values(build_id=build, cluster_id=made[natural_id], **key)
        )

    group("super_theme", "sth:x")
    group("storyline", "thc:s", parent="sth:x")
    member("thc:s", entity_id=c.e["topic:ai-2"])
    group("insight", "ic:i")
    member("ic:i", insight_id=c.n3)
    group("theme", "tc:quiet")
    member("tc:quiet", entity_id=c.e["topic:other"])
    return made


def test_slice_group_is_a_groups_topics_and_the_newest_items_that_carry_them(
    conn: Connection,
) -> None:
    c = Corpus(conn)
    _groups_build(c)
    with _statements(conn) as seen:
        got = graph.slice_group(conn, "thc:s", viewer=Viewer.ADMIN)
    # 1 (revision, the group, its topics and items) + 2 item steps + the tail of 4.
    assert len(seen) == 7
    assert got["preset"] == "slice.group" and got["params"]["group"] == "thc:s"
    # topic:ai-2's canonical topic:ai is on items 1 and 2; item 3 is not served.
    assert [i["item_id"] for i in got["items"]] == ["episode:1", "episode:2"]
    assert "topic:ai" in _ids(got) and "topic:ai-2" not in _ids(got)
    assert {g["id"] for g in got["groups"]} >= {"thc:s", "sth:x"}
    assert got["unknown_seeds"] == []


def test_a_super_theme_reaches_its_child_groups_topics_and_an_insight_cluster_its_items(
    conn: Connection,
) -> None:
    c = Corpus(conn)
    _groups_build(c)
    sup = graph.slice_group(conn, "sth:x", viewer=Viewer.ADMIN)
    assert [i["item_id"] for i in sup["items"]] == ["episode:1", "episode:2"]
    assert "topic:ai" in _ids(sup)
    ins = graph.slice_group(conn, "ic:i", viewer=Viewer.ADMIN)
    assert [i["item_id"] for i in ins["items"]] == ["episode:2"]
    quiet = graph.slice_group(conn, "tc:quiet", viewer=Viewer.ADMIN)
    assert quiet["items"] == [] and quiet["unknown_seeds"] == []


def test_an_unknown_group_or_one_only_in_a_retired_build_is_an_unknown_seed(
    conn: Connection,
) -> None:
    c = Corpus(conn)
    made = _groups_build(c)
    assert graph.slice_group(conn, "thc:none", viewer=Viewer.ADMIN)["unknown_seeds"] == ["thc:none"]
    conn.execute(cluster_builds.update().values(state="retired"))
    gone = graph.slice_group(conn, "thc:s", viewer=Viewer.ADMIN)
    assert gone["unknown_seeds"] == ["thc:s"] and gone["nodes"] == []
    assert made["thc:s"]


def test_slice_group_cuts_its_items_at_the_budget(conn: Connection) -> None:
    c = Corpus(conn)
    _groups_build(c)
    got = graph.slice_group(conn, "thc:s", budget=2, viewer=Viewer.ADMIN)
    assert "budget" in got["truncated"]["reasons"]
    assert len(got["nodes"]) <= 2


def test_a_group_with_more_topics_than_the_budget_still_shows_its_items(
    conn: Connection,
) -> None:
    # Database's review of #2628: topics admitted first left a wide storyline no items at all.
    c = Corpus(conn)
    made = _groups_build(c)
    build = conn.execute(select(cluster_builds.c.build_id)).scalar_one()
    wide = _one(conn, cluster_ids, kind="storyline", natural_id="thc:wide")
    conn.execute(
        insert(clusters).values(
            position=0, build_id=build, cluster_id=wide, kind="storyline", label="w"
        )
    )
    for name in ("topic:ai-2", "topic:other", "person:ann"):
        conn.execute(
            insert(cluster_members).values(build_id=build, cluster_id=wide, entity_id=c.e[name])
        )
    got = graph.slice_group(conn, "thc:wide", budget=2, viewer=Viewer.ADMIN)
    assert [i["item_id"] for i in got["items"]] == ["episode:1"]
    assert len(got["nodes"]) <= 2 and "budget" in got["truncated"]["reasons"]
    # With room for every topic and both items, nothing is cut for the rule.
    roomy = graph.slice_group(conn, "thc:wide", budget=50, viewer=Viewer.ADMIN)
    assert [i["item_id"] for i in roomy["items"]] == ["episode:1", "episode:2"]
    assert {"topic:ai", "topic:other", "person:ann"} <= _ids(roomy)
    assert made["thc:s"]


def test_expand_groups_adds_each_groups_newest_other_items_after_the_primary_ones(
    conn: Connection,
) -> None:
    """The sibling pull (CRFC-004 §2): thc:s has topic:ai-2, whose canonical topic:ai is in the
    7d slice; its newest other item is the old one, outside the window."""
    c = Corpus(conn)
    _groups_build(c)
    c.mention(c.items["old"][0], "topic:ai-2")
    c.insight("nold", c.items["old"], 0, about=["topic:ai"])
    plain = graph.slice_recent(conn, window="7d", min_items=1, now=T0, viewer=Viewer.ADMIN)
    assert [i["item_id"] for i in plain["items"]] == ["episode:1", "episode:2"]
    with _statements(conn) as seen:
        got = graph.slice_recent(
            conn, window="7d", min_items=1, now=T0, expand_groups=1, viewer=Viewer.ADMIN
        )
    # decision 9: 1 + 2 + 4, and with expand_groups +1 to choose the items and +2 for their edges.
    assert len(seen) == 10
    assert [i["item_id"] for i in got["items"]] == ["episode:1", "episode:2", "episode:old"]
    assert got["params"]["expand_groups"] == 1
    assert got["applied_window"] == "7d"


def test_expand_groups_takes_each_groups_own_newest_item(conn: Connection) -> None:
    """Two groups in the slice, one item each: each group's newest is chosen from its own members,
    not from every group's."""
    c = Corpus(conn)
    _groups_build(c)
    c.mention(c.items["1"][0], "topic:other")
    c.mention(c.items["old"][0], "topic:ai-2")
    older, _ = c.item("older", T0 - timedelta(days=90))
    c.mention(older, "topic:other")
    got = graph.slice_recent(
        conn, window="7d", min_items=1, now=T0, expand_groups=1, viewer=Viewer.ADMIN
    )
    assert [i["item_id"] for i in got["items"]] == [
        "episode:1",
        "episode:2",
        "episode:old",
        "episode:older",
    ]


def test_expand_groups_with_no_sibling_sends_no_item_steps_and_a_full_budget_none(
    conn: Connection,
) -> None:
    c = Corpus(conn)
    _groups_build(c)
    with _statements(conn) as seen:
        got = graph.slice_recent(
            conn, window="7d", min_items=1, now=T0, expand_groups=2, viewer=Viewer.ADMIN
        )
    # The choosing statement finds no other item (item 3 is not served): no item steps.
    assert len(seen) == 8
    assert [i["item_id"] for i in got["items"]] == ["episode:1", "episode:2"]
    c.mention(c.items["old"][0], "topic:ai-2")
    full = graph.slice_recent(
        conn, window="7d", min_items=1, now=T0, budget=2, expand_groups=1, viewer=Viewer.ADMIN
    )
    assert "episode:old" not in {i["item_id"] for i in full["items"]}
    with pytest.raises(ValueError, match="expand_groups"):
        graph.slice_recent(conn, now=T0, expand_groups=-1, viewer=Viewer.ADMIN)


def test_groups_summary_is_every_group_of_a_kind_with_children_and_link_weights(
    conn: Connection,
) -> None:
    c = Corpus(conn)
    made = _groups_build(c)
    build = conn.execute(
        select(cluster_builds.c.build_id).where(cluster_builds.c.state == "published")
    ).scalar_one()
    other = _one(conn, cluster_ids, kind="super_theme", natural_id="sth:y")
    conn.execute(
        insert(clusters).values(
            position=0, build_id=build, cluster_id=other, kind="super_theme", label="Y"
        )
    )
    a, b = sorted((made["sth:x"], other))
    conn.execute(
        insert(cluster_links).values(build_id=build, kind="super_theme", a=a, b=b, weight=4)
    )
    # A retired build's groups and links are not read.
    old = _one(conn, cluster_builds, rule_version="test/1", state="retired")
    gone = _one(conn, cluster_ids, kind="super_theme", natural_id="sth:old")
    conn.execute(
        insert(clusters).values(
            position=0, build_id=old, cluster_id=gone, kind="super_theme", label="old"
        )
    )
    before = _revision(conn)
    with _statements(conn) as seen:
        got = graph.groups_summary(conn, "super_theme", viewer=Viewer.ADMIN)
    assert len(seen) == 1
    assert got["preset"] == "groups.summary" and got["params"] == {"kind": "super_theme"}
    assert got["corpus_revision"] == before == _revision(conn)
    assert got["groups"] == [
        {
            "id": "sth:x",
            "kind": "super_theme",
            "label": "sth:x",
            "parent_id": None,
            "child_count": 1,
        },
        {"id": "sth:y", "kind": "super_theme", "label": "Y", "parent_id": None, "child_count": 0},
    ]
    assert got["links"] == [{"a": "sth:x", "b": "sth:y", "weight": 4}]
    storylines = graph.groups_summary(conn, "storyline", viewer=Viewer.ADMIN)
    assert storylines["groups"] == [
        {
            "id": "thc:s",
            "kind": "storyline",
            "label": "thc:s",
            "parent_id": "sth:x",
            "child_count": 0,
        }
    ]
    assert storylines["links"] == []


def test_groups_summary_shows_the_public_only_groups_it_reaches_and_their_parents(
    conn: Connection,
) -> None:
    """RFC-138 §3: the cluster build is made over every audience, so a group whose members only a
    show in review carries is the admin's alone (its label names that show's topics); a parent
    with no members of its own is kept by a child the public reaches."""
    c = Corpus(conn)
    _groups_build(c)
    i2, _ = c.items["2"]
    c.mention(i2, "topic:other")
    conn.execute(
        content_items.update().where(content_items.c.item_id == i2).values(audience="review")
    )

    def ids(kind: str, viewer: Viewer) -> list[tuple[str, int]]:
        got = graph.groups_summary(conn, kind, viewer=viewer)
        return [(g["id"], g["child_count"]) for g in got["groups"]]

    # tc:quiet's topic and ic:i's insight are on item 2 only, now in review. tc:quiet is one
    # topic, which M4 hides from everyone since themes follow clusters_of_kind (2026-12-13).
    assert ids("theme", Viewer.ADMIN) == []
    assert ids("theme", Viewer.PUBLIC) == []
    assert ids("insight", Viewer.ADMIN) == [("ic:i", 0)]
    assert ids("insight", Viewer.PUBLIC) == []
    # thc:s's topic:ai-2 joins topic:ai, which public item 1 carries; sth:x is kept by it.
    assert ids("storyline", Viewer.PUBLIC) == [("thc:s", 0)]
    assert ids("super_theme", Viewer.PUBLIC) == [("sth:x", 1)]


def _review_only_topic(c: Corpus) -> None:
    """The groups build, with topic:other on item 2 only and item 2 in review: tc:quiet is
    review-only, and thc:s gains topic:other as a second member beside its public topic."""
    made = _groups_build(c)
    i2, _ = c.items["2"]
    c.mention(i2, "topic:other")
    published = cluster_builds.c.state == "published"
    build = c.conn.execute(select(cluster_builds.c.build_id).where(published)).scalar_one()
    c.conn.execute(
        insert(cluster_members).values(
            build_id=build, cluster_id=made["thc:s"], entity_id=c.e["topic:other"]
        )
    )
    c.conn.execute(
        content_items.update().where(content_items.c.item_id == i2).values(audience="review")
    )


@pytest.mark.filterwarnings("error::sqlalchemy.exc.SAWarning")  # a cartesian EXISTS
def test_slice_group_answers_the_public_for_a_review_only_group_as_for_no_group(
    conn: Connection,
) -> None:
    """RFC-138 §3 (Public's review, reproduced): groups.summary hid tc:quiet from the public
    while slice.group served it, its topics' labels and all."""
    c = Corpus(conn)
    _review_only_topic(c)
    quiet = graph.slice_group(conn, "tc:quiet", viewer=Viewer.PUBLIC)
    none = graph.slice_group(conn, "tc:none", viewer=Viewer.PUBLIC)
    assert quiet["unknown_seeds"] == ["tc:quiet"] and none["unknown_seeds"] == ["tc:none"]
    assert quiet["nodes"] == none["nodes"] == [] and quiet["groups"] == none["groups"]
    # The admin still reads it.
    assert "topic:other" in _ids(graph.slice_group(conn, "tc:quiet", viewer=Viewer.ADMIN))


@pytest.mark.filterwarnings("error::sqlalchemy.exc.SAWarning")  # a cartesian EXISTS
def test_slice_group_admits_to_the_public_only_the_members_a_public_item_carries(
    conn: Connection,
) -> None:
    c = Corpus(conn)
    _review_only_topic(c)
    public = graph.slice_group(conn, "thc:s", viewer=Viewer.PUBLIC)
    assert "topic:ai" in _ids(public) and "topic:other" not in _ids(public)
    assert "topic:other" in _ids(graph.slice_group(conn, "thc:s", viewer=Viewer.ADMIN))


@pytest.mark.filterwarnings("error::sqlalchemy.exc.SAWarning")  # a cartesian EXISTS
def test_slice_neighbourhood_answers_the_public_for_a_review_only_seed_as_for_no_seed(
    conn: Connection,
) -> None:
    """An existence and label oracle otherwise: a guessed id came back with its label."""
    c = Corpus(conn)
    _review_only_topic(c)
    other = graph.slice_neighbourhood(conn, "topic:other", "node.items", viewer=Viewer.PUBLIC)
    none = graph.slice_neighbourhood(conn, "topic:none", "node.items", viewer=Viewer.PUBLIC)
    assert other["unknown_seeds"] == ["topic:other"] and none["unknown_seeds"] == ["topic:none"]
    assert other["nodes"] == none["nodes"] == []
    admin = graph.slice_neighbourhood(conn, "topic:other", "node.items", viewer=Viewer.ADMIN)
    assert admin["unknown_seeds"] == [] and "topic:other" in _ids(admin)


def test_groups_summary_refuses_an_unknown_kind_and_is_empty_without_a_published_build(
    conn: Connection,
) -> None:
    Corpus(conn)
    with pytest.raises(graph.UnknownKind):
        graph.groups_summary(conn, "galaxy", viewer=Viewer.PUBLIC)
    before = _revision(conn)
    empty = graph.groups_summary(conn, "theme", viewer=Viewer.PUBLIC)
    assert (
        empty["groups"] == []
        and empty["links"] == []
        and empty["corpus_revision"] == before == _revision(conn)
    )


def test_the_preset_caches_probe_reads_the_revision_and_published_build() -> None:
    """server.graph_presets keys its cache on what this statement reads (ADR-183 decision 11)."""
    from podcast_scraper.server import graph_presets

    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    try:
        revision, build = graph_presets._probe(engine)
        with engine.connect() as conn:
            expected = conn.execute(
                text("SELECT revision FROM corpus.corpus_revision WHERE id = 1")
            ).scalar_one()
            published = conn.execute(
                text("SELECT build_id FROM corpus.projection_builds WHERE state = 'published'")
            ).scalar()
        assert (revision, build) == (expected, published)
    finally:
        engine.dispose()


def test_held_items_are_left_out_and_the_shared_nodes_they_reach_are_stubs(
    conn: Connection,
) -> None:
    """exclude_items (decision 8): episode:1 is held. Its node, its insights and quote and its
    item-scoped edges are not sent; topic:ai, person:bob and the source, which it also reaches,
    come back as stubs, so episode:2's edges to them do not dangle. No statement is added."""
    Corpus(conn)
    with _statements(conn) as seen:
        got = graph.slice_recent(
            conn, window="7d", min_items=1, now=T0, exclude_items=["episode:1"], viewer=Viewer.ADMIN
        )
    assert len(seen) == 7
    assert got["params"]["exclude_items"] == ["episode:1"]
    assert [i["item_id"] for i in got["items"]] == ["episode:2"]
    nodes = {n["id"]: n for n in got["nodes"]}
    assert not {"episode:1", "insight:n1", "insight:n2", "quote:1", "person:ann"} & set(nodes)
    for stub in ("topic:ai", "person:bob", "podcast:s"):
        assert nodes[stub] == {"id": stub, "type": nodes[stub]["type"], "held": True}
    assert nodes["episode:2"].get("held") is None and nodes["insight:n3"].get("held") is None
    assert all(e.get("item_id") != "episode:1" for e in got["edges"])
    assert ("MENTIONS", "topic:ai", "episode:2") in _edges(got)
    assert ("HAS_ITEM", "podcast:s", "episode:2") in _edges(got)


def test_held_items_leave_item_slices_walks_and_groups(conn: Connection) -> None:
    c = Corpus(conn)
    _groups_build(c)
    items = graph.slice_items(
        conn, ["episode:1", "episode:2"], exclude_items=["episode:1"], viewer=Viewer.ADMIN
    )
    assert [i["item_id"] for i in items["items"]] == ["episode:2"] and items["unknown_seeds"] == []
    walk = graph.slice_neighbourhood(
        conn, "topic:ai", "node.items", exclude_items=["episode:1"], viewer=Viewer.ADMIN
    )
    assert {n["id"] for n in walk["nodes"] if n["type"] == "ContentItem"} == {"episode:2"}
    assert {i["item_id"] for i in walk["items"]} == {"episode:2"}
    group = graph.slice_group(conn, "thc:s", exclude_items=["episode:2"], viewer=Viewer.ADMIN)
    assert [i["item_id"] for i in group["items"]] == ["episode:1"]


def test_without_held_items_no_node_is_a_stub_and_the_bound_is_refused(conn: Connection) -> None:
    Corpus(conn)
    got = graph.slice_items(
        conn, ["episode:1", "episode:2"], exclude_items=["episode:none"], viewer=Viewer.ADMIN
    )
    assert all("held" not in n for n in got["nodes"])
    assert len(got["items"]) == 2
    with pytest.raises(ValueError, match="exclude_items"):
        graph.slice_items(
            conn,
            ["episode:1"],
            exclude_items=[f"episode:{n}" for n in range(2_001)],
            viewer=Viewer.ADMIN,
        )


def test_no_edge_statement_trips_the_cartesian_product_lint() -> None:
    """SQLAlchemy's FROM linter cannot see a join written in the WHERE of an EXISTS nested in a
    LATERAL, so ``_quoted`` and ``quote_shown`` warned "cartesian product" on every edge that
    reads them (11 warnings over 9 statements); the join is in the FROM instead."""
    import warnings

    from sqlalchemy.dialects import postgresql
    from sqlalchemy.sql import compiler

    lint = compiler.COLLECT_CARTESIAN_PRODUCTS | compiler.WARN_LINTING
    got = []
    for name, edge in graph.EDGES.items():
        for direction, build in (("out", edge.out), ("in", edge.in_)):
            for viewer in Viewer:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    build("p0", viewer).compile(dialect=postgresql.dialect(), linting=lint)
                got += [f"{name} {direction}: {w.message}" for w in caught]
    assert got == []


def test_a_source_and_its_publisher_in_one_slice_are_joined_by_published_by(
    conn: Connection,
) -> None:
    """``sources.publisher_id`` (corpus_writer.merge_source) is the slice's PUBLISHED_BY edge,
    from the source to its org; a publisher stored as a merged member reaches its canonical."""
    c = Corpus(conn)
    c.tag(c.n1, "org:acme", "MENTIONS_ORG")
    got = graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)
    assert ("PUBLISHED_BY", "podcast:s", "org:acme") in _edges(got)
    member = c.entity("org:acme-2")
    conn.execute(
        update(entities).where(entities.c.entity_id == member).values(canonical_id=c.e["org:acme"])
    )
    conn.execute(update(sources).values(publisher_id=member))
    got = graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)
    assert ("PUBLISHED_BY", "podcast:s", "org:acme") in _edges(got)
    conn.execute(update(sources).values(publisher_id=None))
    got = graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)
    assert not any(e[0] == "PUBLISHED_BY" for e in _edges(got))


def test_carried_by_keeps_the_entities_an_item_the_viewer_sees_carries(conn: Connection) -> None:
    """An entity's image or card for the public: only one a public item carries (RFC-138 §3)."""
    c = Corpus(conn)
    _review_only_topic(c)
    asked = ["topic:other", "topic:ai", "topic:none"]
    assert graph.carried_by(conn, asked, viewer=Viewer.PUBLIC) == {"topic:ai"}
    assert graph.carried_by(conn, asked, viewer=Viewer.ADMIN) == {"topic:other", "topic:ai"}
    assert graph.carried_by(conn, [], viewer=Viewer.PUBLIC) == set()


def test_carried_by_answers_for_more_ids_than_one_statement_may_bind(conn: Connection) -> None:
    """Postgres binds at most 65,535 parameters in a statement, and the walk corpus's
    temporal_velocity alone names 40,764 ids for the enrichment screen (2026-12-13): 70,000 ids
    raised OperationalError. The answer is the same as for the few ids that are entities."""
    c = Corpus(conn)
    _review_only_topic(c)
    asked = [f"topic:none-{i}" for i in range(70_000)] + ["topic:other", "topic:ai"]
    assert graph.carried_by(conn, asked, viewer=Viewer.PUBLIC) == {"topic:ai"}
    assert graph.carried_by(conn, asked, viewer=Viewer.ADMIN) == {"topic:other", "topic:ai"}


def test_the_types_of_the_reached_entities_are_read_for_more_ids_than_one_statement_may_bind(
    conn: Connection,
) -> None:
    """A walk's last step reaches up to FANOUT entities from each of up to MAX_BUDGET frontier
    nodes, bounded only by the corpus's entities (105,811 in the walk corpus, 2026-12-13); one IN
    over 70,000 ids raised OperationalError (65,535 bind parameters)."""
    c = Corpus(conn)
    _review_only_topic(c)
    ai = c.e["topic:ai"]
    asked = [ai] + list(range(10_000_000, 10_070_000))
    assert graph._entity_types(conn, asked) == {ai: "Topic"}


@contextlib.contextmanager
def _jit_at_carried(connection: Connection) -> Iterator[list[str]]:
    """The session's ``jit`` as each of ``carried_by``'s own statements starts, asked on the
    driver's connection from inside the statement hook."""
    seen: list[str] = []

    def hook(_conn: Any, cursor: Any, statement: str, *_a: Any) -> None:
        if "natural_id IN" in statement and "set_config" not in statement:
            seen.append(cursor.connection.execute("SELECT current_setting('jit')").fetchone()[0])

    event.listen(connection, "before_cursor_execute", hook)
    try:
        yield seen
    finally:
        event.remove(connection, "before_cursor_execute", hook)


def test_carried_by_runs_without_jit_and_leaves_the_session_s_jit_as_it_was(
    conn: Connection,
) -> None:
    """The trend's 71,339 ids made four statements of an estimated cost of 534,032, past
    ``jit_optimize_above_cost``: JIT was 468 of each one's 704 ms, which ran in 245 ms without
    it (the prod-shaped copy, 2026-12-30). Inside a caller's transaction the setting is the
    caller's again after the call."""
    c = Corpus(conn)
    _review_only_topic(c)
    before = conn.execute(text("SELECT current_setting('jit')")).scalar_one()
    asked = [f"topic:none-{i}" for i in range(25_000)] + ["topic:other", "topic:ai"]
    with _jit_at_carried(conn) as seen:
        assert graph.carried_by(conn, asked, viewer=Viewer.PUBLIC) == {"topic:ai"}
    assert seen == ["off", "off"]
    assert conn.execute(text("SELECT current_setting('jit')")).scalar_one() == before


def test_carried_by_on_an_autocommit_read_leaves_no_transaction_and_no_setting() -> None:
    """A read connection is autocommit (``engines.read_connection``): the setting lives in a
    transaction of its own, which is closed when the call returns."""
    from psycopg.pq import TransactionStatus

    from podcast_scraper.db.engines import read_connection

    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    try:
        with read_connection(engine) as read:
            before = read.execute(text("SELECT current_setting('jit')")).scalar_one()
            with _jit_at_carried(read) as seen:
                assert graph.carried_by(read, ["topic:absent"], viewer=Viewer.PUBLIC) == set()
            assert seen == ["off"]
            driver = read.connection.driver_connection
            assert driver is not None
            assert driver.info.transaction_status == TransactionStatus.IDLE
            assert read.execute(text("SELECT current_setting('jit')")).scalar_one() == before
    finally:
        engine.dispose()


def test_carried_by_knows_a_person_who_only_speaks_in_a_quote(conn: Connection) -> None:
    """A quote's speaker is carried by the quote's item (Public's review: it failed closed)."""
    c = Corpus(conn)
    c.entity("person:quoted")
    c.quote(c.items["1"], "person:quoted", c.n2, "only")
    assert graph.carried_by(conn, ["person:quoted"], viewer=Viewer.PUBLIC) == {"person:quoted"}


def test_a_group_s_label_names_the_public_no_topic_only_a_show_in_review_carries(
    conn: Connection,
) -> None:
    """HIGH-1's pattern in the slice's groups catalogue (database's audit, item 4): the stored
    label of a group is its anchor's or a member's name, and the build is made over every
    audience. thc:s, named for topic:other (review-only), anchored on it, is shown to the public
    by its public member's name; the admin keeps the stored one."""
    c = Corpus(conn)
    _review_only_topic(c)
    other = conn.execute(
        select(entities.c.label).where(entities.c.entity_id == c.e["topic:other"])
    ).scalar_one()
    conn.execute(
        clusters.update()
        .where(clusters.c.kind == "storyline")
        .values(label=other, anchor_entity_id=c.e["topic:other"])
    )
    public = graph.slice_items(conn, ["episode:1"], viewer=Viewer.PUBLIC)
    admin = graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)
    assert {g["id"]: g["label"] for g in admin["groups"]}["thc:s"] == other
    shown = {g["id"]: g["label"] for g in public["groups"]}
    assert "thc:s" in shown and shown["thc:s"] != other
    assert other not in repr(public)


@pytest.mark.filterwarnings("error::sqlalchemy.exc.SAWarning")  # a cartesian EXISTS
def test_a_group_whose_id_spells_a_review_only_topic_is_not_in_the_public_s_slices(
    conn: Connection,
) -> None:
    """Database's ruling (a): thc:s renamed thc:topic-other, the slug of topic:other's name
    (review-only), keeps its public member topic:ai-2, yet its id names topic:other. For the
    public it is in no node's groups, not in the catalogue, and slice.group answers it as an
    unknown id; its super-theme loses it as a child, not its own place. The admin keeps it."""
    c = Corpus(conn)
    _review_only_topic(c)
    conn.execute(
        cluster_ids.update()
        .where(cluster_ids.c.natural_id == "thc:s")
        .values(natural_id="thc:topic-other")
    )
    public = graph.slice_items(conn, ["episode:1"], viewer=Viewer.PUBLIC)
    assert "topic-other" not in repr(public)
    by_id = graph.slice_group(conn, "thc:topic-other", viewer=Viewer.PUBLIC)
    none = graph.slice_group(conn, "thc:none", viewer=Viewer.PUBLIC)
    assert by_id["unknown_seeds"] == ["thc:topic-other"]
    assert by_id["nodes"] == none["nodes"] == []
    assert graph.clusters_named_for_unseen(conn, viewer=Viewer.PUBLIC) == {"thc:topic-other"}
    summary = graph.groups_summary(conn, "storyline", viewer=Viewer.PUBLIC)
    assert "topic-other" not in repr(summary)
    admin_summary = graph.groups_summary(conn, "storyline", viewer=Viewer.ADMIN)
    assert "thc:topic-other" in {g["id"] for g in admin_summary["groups"]}
    admin = graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)
    assert "thc:topic-other" in {g["id"] for g in admin["groups"]}
    assert graph.clusters_named_for_unseen(conn, viewer=Viewer.ADMIN) == frozenset()
