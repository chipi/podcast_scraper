"""The KG reads the board summarizer's reference pass and the digest scheduler make, keyed by the
entities they ask about (prod #46, Player's contract 2026-12-25): each is today's whole-corpus
read's answer for those ids (``kg_entity_ids``, ``get_kg_index``), in a fixed number of statements.

The app-validation corpus is imported into the test database (``tests._corpus_rows``) and served
from rows. On top of the import a test joins every fifth entity of each type to the one before it,
as the identity ledger would, and moves one show to review, so the asked ids cover a variant
(non-canonical) id, an id only a show in review names, and an id only news names. The rows it
changes are put back before it ends.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Connection

from podcast_scraper import perf_cache
from podcast_scraper.db import intents
from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.identity.display import plain_display
from podcast_scraper.server import catalog_cache, kg_index
from tests._database import worker_database_url
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _no_file(*_a: object, **_k: object) -> Any:
    raise AssertionError("served from rows, a KG file was read")


def _counting(db: Connection) -> tuple[list[str], Callable[..., None]]:
    seen: list[str] = []

    def on(*a: object) -> None:
        seen.append(str(a[2]))

    event.listen(db, "before_cursor_execute", on)
    return seen, on


def _statements(seen: list[str]) -> list[str]:
    """The statements run, by first word: a ``bulk_rows`` read is one ``DECLARE`` of a cursor,
    whatever number of ``FETCH``es it reads in, then its ``CLOSE``."""
    return [s.split()[0] for s in seen if s.split()[0] not in ("FETCH", "CLOSE")]


@pytest.fixture
def _groupings_installed() -> Iterator[None]:
    """Rows give themes and storylines only while an installed extension provides groupings."""
    from podcast_scraper.extensions import Extension, use_extensions
    from podcast_scraper.search.groupings import TopicGroupings

    with use_extensions([Extension(name="groupings-provider", groupings=TopicGroupings())]):
        yield


@pytest.fixture
def changed_rows() -> Iterator[dict[str, Any]]:
    """The imported corpus with every fifth entity of each type joined to the one before it, and
    the show of the last KG episode in review; put back after. Yields the review show's source id
    and the ids only news items name."""
    assert catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    before: list[Any] = []
    audiences: list[Any] = []
    no_kg = None
    try:
        with engine.begin() as db:
            before = list(
                db.exec_driver_sql("SELECT entity_id, canonical_id FROM corpus.entities").all()
            )
            db.exec_driver_sql(
                "UPDATE corpus.entities e SET canonical_id = prev.entity_id FROM ("
                " SELECT entity_id,"
                " lag(entity_id) OVER (PARTITION BY type ORDER BY natural_id) AS prev_id,"
                " row_number() OVER (PARTITION BY type ORDER BY natural_id) AS n"
                " FROM corpus.entities WHERE type IN ('person', 'org', 'topic')) j"
                " JOIN corpus.entities prev ON prev.entity_id = j.prev_id"
                " WHERE e.entity_id = j.entity_id AND j.n %% 5 = 0"
            )
            source = db.exec_driver_sql(
                "SELECT source_id FROM corpus.content_items WHERE has_kg AND served > 0"
                " AND content_type = 'podcast_episode' ORDER BY item_id DESC LIMIT 1"
            ).scalar_one()
            audiences = list(
                db.exec_driver_sql(
                    "SELECT item_id, audience FROM corpus.content_items WHERE source_id = %s",
                    (source,),
                ).all()
            )
            db.exec_driver_sql(
                "UPDATE corpus.content_items SET audience = 'review' WHERE source_id = %s",
                (source,),
            )
            news_only = set(
                db.exec_driver_sql(
                    "SELECT e.natural_id FROM corpus.entities e"
                    " JOIN corpus.item_nodes n ON n.entity_id = e.entity_id"
                    " JOIN corpus.content_items c ON c.item_id = n.item_id"
                    " GROUP BY e.natural_id"
                    " HAVING bool_and(c.content_type = 'news_article')"
                ).scalars()
            )
            # One item alone naming an entity, of each kind of change below: the entity is
            # held or not by that item's change alone.
            sole = (
                "SELECT c.item_id, min(e.natural_id) FROM corpus.entities e"
                " JOIN corpus.item_nodes n ON n.entity_id = e.entity_id"
                " JOIN corpus.content_items c ON c.item_id = n.item_id"
                " WHERE e.canonical_id = e.entity_id AND c.served > 0 AND c.content_type = %s"
                " AND NOT EXISTS (SELECT 1 FROM corpus.entities m"
                "  JOIN corpus.item_nodes o ON o.entity_id = m.entity_id"
                "  WHERE m.canonical_id = e.entity_id AND o.item_id <> c.item_id)"
                " AND c.source_id <> %s GROUP BY c.item_id ORDER BY c.item_id LIMIT 1"
            )
            review_news, review_news_id = db.exec_driver_sql(sole, ("news_article", source)).one()
            no_kg, no_kg_id = db.exec_driver_sql(sole, ("podcast_episode", source)).one()
            audiences += db.exec_driver_sql(
                "SELECT item_id, audience FROM corpus.content_items WHERE item_id = %s",
                (review_news,),
            ).all()
            db.exec_driver_sql(
                "UPDATE corpus.content_items SET audience = 'review' WHERE item_id = %s",
                (review_news,),
            )
            db.exec_driver_sql(
                "UPDATE corpus.content_items SET has_kg = false WHERE item_id = %s", (no_kg,)
            )
        perf_cache.clear(kg_index._IDS_NS)
        perf_cache.clear(kg_index._INDEX_NS)
        yield {
            "review_source": source,
            "news_only": news_only,
            "review_news_id": review_news_id,
            "no_kg_id": no_kg_id,
        }
    finally:
        with engine.begin() as db:
            for entity_id, canonical_id in before:
                db.exec_driver_sql(
                    "UPDATE corpus.entities SET canonical_id = %s WHERE entity_id = %s"
                    " AND canonical_id IS DISTINCT FROM %s",
                    (canonical_id, entity_id, canonical_id),
                )
            for item_id, audience in audiences:
                db.exec_driver_sql(
                    "UPDATE corpus.content_items SET audience = %s WHERE item_id = %s",
                    (audience, item_id),
                )
            if no_kg is not None:
                db.exec_driver_sql(
                    "UPDATE corpus.content_items SET has_kg = true WHERE item_id = %s", (no_kg,)
                )
        engine.dispose()
        perf_cache.clear(kg_index._IDS_NS)
        perf_cache.clear(kg_index._INDEX_NS)


def _from_rows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_person_map: bool) -> Path:
    monkeypatch.setattr(kg_index, "person_display", lambda root: plain_display(Path(root)))
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(kg_index, "load_json_artifact", _no_file)
    if with_person_map:
        # Common's entity_id_map on rows is the rows' join (Player, 2026-12-25): both reads get it.
        monkeypatch.setattr(
            kg_index,
            "_canonical_person_ids",
            lambda _root: kg_index.served_entity_id_map(("person",)),
        )
        monkeypatch.setattr(kg_index, "_person_map_owned", lambda: True)
    else:
        monkeypatch.setattr(kg_index, "_canonical_person_ids", lambda _root: {})
        monkeypatch.setattr(kg_index, "_person_map_owned", lambda: False)
    return tmp_path / "no-corpus-here"


def _asked(
    conn: Connection, every: kg_index.KgEntityIds, changed: dict[str, Any]
) -> dict[str, list[str]]:
    """Per kind: some present ids, every variant id, the ids only news names, the id only a news
    item in review names, the id only an episode with no KG names, an id only the show in review
    names (present for the admin only) and an unknown id."""
    news_only = changed["news_only"] | {changed["review_news_id"], changed["no_kg_id"]}
    variants = intents.entity_id_map(conn, ("person", "org", "topic"))
    written = {
        kind: sorted(
            conn.exec_driver_sql(
                "SELECT natural_id FROM corpus.entities WHERE type = %s", (t,)
            ).scalars()
        )
        for kind, t in (("topics", "topic"), ("persons", "person"), ("organizations", "org"))
    }
    out: dict[str, list[str]] = {}
    for kind, ids in written.items():
        present = sorted(getattr(every, kind))
        chosen = set(present[::4]) | {i for i in ids if i in variants} | (set(ids) & news_only)
        prefix = {"topics": "topic:", "persons": "person:", "organizations": "org:"}[kind]
        out[kind] = sorted(chosen) + [f"{prefix}no-such-entity"]
    return out


@pytest.mark.parametrize("with_person_map", [False, True])
@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
def test_kg_entity_ids_among_are_the_asked_ids_kg_entity_ids_holds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed_rows: dict[str, Any],
    viewer: Viewer,
    with_person_map: bool,
) -> None:
    from tests._small_intent_cap import at_the_real_cap

    # One statement up to the real cap; its callers chunk by it (``tests._small_intent_cap``).
    at_the_real_cap(monkeypatch)
    from tests._corpus_rows import corpus_rows_settled

    root = _from_rows(monkeypatch, tmp_path, with_person_map)
    with corpus_rows_settled():
        whole = kg_index.kg_entity_ids(root, viewer=viewer)
        admin = kg_index.kg_entity_ids(root, viewer=Viewer.ADMIN)
        public = kg_index.kg_entity_ids(root, viewer=Viewer.PUBLIC)
        with read_connection(corpus_ro_engine()) as conn:
            asked = _asked(conn, admin, changed_rows)
            seen, on = _counting(conn)
            try:
                got = kg_index.kg_entity_ids_among(conn, viewer=viewer, **asked)
                empty = kg_index.kg_entity_ids_among(
                    conn, topics=[], persons=[], organizations=[], viewer=viewer
                )
            finally:
                event.remove(conn, "before_cursor_execute", on)
    expected = kg_index.KgEntityIds(
        topics=frozenset(asked["topics"]) & whole.topics,
        persons=frozenset(asked["persons"]) & whole.persons,
        organizations=frozenset(asked["organizations"]) & whole.organizations,
    )
    assert got == expected
    assert empty == kg_index.KgEntityIds(frozenset(), frozenset(), frozenset())
    # entity_id_map_of, kg_nodes_naming, catalog_items_naming, served_news_items_naming.
    assert _statements(seen) == ["SELECT", "DECLARE", "DECLARE", "DECLARE"], seen
    every_asked = {i for ids in asked.values() for i in ids}
    # The asked set holds each case, or the equality above proves nothing about it.
    assert every_asked & (admin.topics - public.topics), "no id only the show in review names"
    assert (
        every_asked
        & changed_rows["news_only"]
        & (admin.topics | admin.persons | admin.organizations)
    )
    variants = set(intents_variants(root))
    assert every_asked & variants, "no variant id asked"
    assert any(i in got.topics for i in asked["topics"]) and got.persons
    held = admin.topics | admin.persons | admin.organizations
    shown = public.topics | public.persons | public.organizations
    review_news, no_kg = changed_rows["review_news_id"], changed_rows["no_kg_id"]
    assert review_news in every_asked and review_news in held and review_news not in shown
    assert no_kg in every_asked and no_kg not in held


def intents_variants(_root: Path) -> list[str]:
    with read_connection(corpus_ro_engine()) as conn:
        return list(intents.entity_id_map(conn, ("person", "org", "topic")))


@pytest.fixture
def storyline_rows(changed_rows: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """On top of :func:`changed_rows`, two storylines of the published build changed:

    - the middle one's member topics' podcast episodes moved to review (its news untouched);
    - the last one's members replaced by one topic only news names, with one public news item
      scored into it, so it has no episode and opens only with news shown.

    Put back after."""
    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    audiences: list[Any] = []
    details: list[Any] = []
    members: list[Any] = []
    cluster_id = None
    try:
        with engine.begin() as db:
            published = db.exec_driver_sql(
                "SELECT build_id FROM corpus.cluster_builds WHERE state = 'published'"
            ).scalar_one()
            last_two = list(
                db.exec_driver_sql(
                    "SELECT c.cluster_id, i.natural_id FROM corpus.clusters c"
                    " JOIN corpus.cluster_ids i ON i.cluster_id = c.cluster_id"
                    " WHERE c.kind = 'storyline' AND c.build_id = %s"
                    " ORDER BY c.position DESC LIMIT 2",
                    (published,),
                ).all()
            )
            assert len(last_two) == 2
            naming = (
                "SELECT DISTINCT n.item_id FROM corpus.cluster_members m"
                " JOIN corpus.entities t ON t.entity_id = m.entity_id"
                " JOIN corpus.entities g ON g.canonical_id = t.canonical_id"
                " JOIN corpus.item_nodes n ON n.entity_id = g.entity_id"
                " JOIN corpus.content_items c ON c.item_id = n.item_id"
                " WHERE m.build_id = %s AND m.cluster_id = %s"
                " AND c.content_type = 'podcast_episode'"
            )
            items = [r[0] for r in db.exec_driver_sql(naming, (published, last_two[1][0]))]
            cluster_id = last_two[0][0]
            members = [
                r[0]
                for r in db.exec_driver_sql(
                    "SELECT to_jsonb(m) FROM corpus.cluster_members m"
                    " WHERE m.build_id = %s AND m.cluster_id = %s",
                    (published, cluster_id),
                )
            ]
            news_topic = db.exec_driver_sql(
                "SELECT e.entity_id FROM corpus.entities e"
                " JOIN corpus.item_nodes n ON n.entity_id = e.entity_id"
                " JOIN corpus.content_items c ON c.item_id = n.item_id"
                " WHERE e.type = 'topic' AND e.canonical_id = e.entity_id"
                " GROUP BY e.entity_id HAVING bool_and(c.content_type = 'news_article'"
                " AND c.served > 0)"
                " ORDER BY e.entity_id LIMIT 1"
            ).scalar_one()
            db.exec_driver_sql(
                "DELETE FROM corpus.cluster_members WHERE build_id = %s AND cluster_id = %s",
                (published, cluster_id),
            )
            db.exec_driver_sql(
                "INSERT INTO corpus.cluster_members"
                " SELECT * FROM jsonb_populate_record(NULL::corpus.cluster_members,"
                " %s::jsonb || jsonb_build_object('entity_id', %s::bigint))",
                (json.dumps(members[0]), news_topic),
            )
            news_items = [
                r[0]
                for r in db.exec_driver_sql(
                    "SELECT item_id FROM corpus.item_nodes WHERE entity_id = %s", (news_topic,)
                )
            ]
            audiences = list(
                db.exec_driver_sql(
                    "SELECT item_id, audience FROM corpus.content_items WHERE item_id = ANY(%s)",
                    (items + news_items,),
                ).all()
            )
            db.exec_driver_sql(
                "UPDATE corpus.content_items SET audience = 'review' WHERE item_id = ANY(%s)",
                (items,),
            )
            db.exec_driver_sql(
                "UPDATE corpus.content_items SET audience = 'public' WHERE item_id = ANY(%s)",
                (news_items,),
            )
            article = db.exec_driver_sql(
                "SELECT natural_id FROM corpus.content_items WHERE item_id = %s",
                (min(news_items),),
            ).scalar_one()
            details = list(
                db.exec_driver_sql(
                    "SELECT build_id, detail FROM corpus.clusters WHERE cluster_id = %s"
                    " AND build_id = %s",
                    (cluster_id, published),
                ).all()
            )
            db.exec_driver_sql(
                "UPDATE corpus.clusters SET detail = detail || jsonb_build_object("
                " 'news_scores', jsonb_build_object(%s::text, 1.0)) WHERE cluster_id = %s"
                " AND build_id = %s",
                (article, cluster_id, published),
            )
        perf_cache.clear(kg_index._IDS_NS)
        perf_cache.clear(kg_index._INDEX_NS)
        yield {"review_only": last_two[1][1], "news_only": last_two[0][1]}
    finally:
        with engine.begin() as db:
            for item_id, audience in audiences:
                db.exec_driver_sql(
                    "UPDATE corpus.content_items SET audience = %s WHERE item_id = %s",
                    (audience, item_id),
                )
            for build_id, detail in details:
                db.exec_driver_sql(
                    "UPDATE corpus.clusters SET detail = %s::jsonb"
                    " WHERE cluster_id = %s AND build_id = %s",
                    (json.dumps(detail), cluster_id, build_id),
                )
            if members:
                db.exec_driver_sql(
                    "DELETE FROM corpus.cluster_members WHERE cluster_id = %s"
                    " AND build_id = (SELECT build_id FROM corpus.cluster_builds"
                    " WHERE state = 'published')",
                    (cluster_id,),
                )
                for member in members:
                    db.exec_driver_sql(
                        "INSERT INTO corpus.cluster_members SELECT * FROM"
                        " jsonb_populate_record(NULL::corpus.cluster_members, %s::jsonb)",
                        (json.dumps(member),),
                    )
        engine.dispose()
        perf_cache.clear(kg_index._IDS_NS)
        perf_cache.clear(kg_index._INDEX_NS)


@pytest.mark.usefixtures("_groupings_installed")
@pytest.mark.parametrize("news", [False, True])
@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
def test_storyline_opens_among_is_whether_the_storyline_card_opens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    storyline_rows: dict[str, Any],
    viewer: Viewer,
    news: bool,
) -> None:
    """``storyline_opens_among``: per asked id, whether ``build_storyline_card`` gives a card
    whose counts hold a type the listener's Show news setting shows, for every storyline of the
    published build, a member topic's id (the card's other form) and an unknown id."""
    from tests._small_intent_cap import at_the_real_cap

    # One statement up to the real cap; its callers chunk by it (``tests._small_intent_cap``).
    at_the_real_cap(monkeypatch)
    from podcast_scraper.content_types import shown_types
    from podcast_scraper.server import relational_view
    from tests._corpus_rows import corpus_rows_settled

    root = _from_rows(monkeypatch, tmp_path, with_person_map=True)
    with corpus_rows_settled():
        with read_connection(corpus_ro_engine()) as conn:
            storylines = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
            asked = [c["natural_id"] for c in storylines]
            asked += [storylines[0]["members"][0]["topic_id"], "thc:no-such-storyline"]
            seen, on = _counting(conn)
            try:
                got = relational_view.storyline_opens_among(conn, asked, viewer=viewer, news=news)
            finally:
                event.remove(conn, "before_cursor_execute", on)

        def opens(sid: str) -> bool:
            card = relational_view.build_storyline_card(root, sid, viewer=viewer, news=news)
            return card is not None and any(k in shown_types(news=news) for k in card.counts)

        expected = {sid: opens(sid) for sid in asked}
    assert got == expected
    assert len(storylines) >= 3
    assert any(expected.values()) and not expected["thc:no-such-storyline"]
    # The two changed storylines open as the fixture made them, or the equality proves nothing.
    review_only, news_only = storyline_rows["review_only"], storyline_rows["news_only"]
    # The storyline map is the public view for everyone (RFC-138 §4): a storyline whose name only
    # items in review carry is no one's.
    assert expected[review_only] is False
    assert expected[news_only] is news
    # Measured, the same for both viewers since the clusters are the public view: the clusters
    # by id, then by member topic for the two asked ids that are no storyline's, the member
    # topics' episodes (three) and the articles (one). None of it grows with the corpus.
    assert len(_statements(seen)) == 16, seen


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN])
def test_kg_episodes_of_entities_are_the_index_s_episodes_of_each_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed_rows: dict[str, Any], viewer: Viewer
) -> None:
    from tests._small_intent_cap import at_the_real_cap

    # One statement up to the real cap; its callers chunk by it (``tests._small_intent_cap``).
    at_the_real_cap(monkeypatch)
    from tests._corpus_rows import corpus_rows_settled

    root = _from_rows(monkeypatch, tmp_path, with_person_map=True)
    with corpus_rows_settled():
        index = kg_index.get_kg_index(root, viewer=viewer)
        admin = kg_index.kg_entity_ids(root, viewer=Viewer.ADMIN)
        with read_connection(corpus_ro_engine()) as conn:
            asked = _asked(conn, admin, changed_rows)
            seen, on = _counting(conn)
            try:
                got = kg_index.kg_episodes_of_entities(
                    conn, topics=asked["topics"], persons=asked["persons"], viewer=viewer
                )
                empty = kg_index.kg_episodes_of_entities(conn, topics=[], persons=[], viewer=viewer)
            finally:
                event.remove(conn, "before_cursor_execute", on)
    expected = {
        **{t: [e.row for e in index.topic_episodes(t)] for t in asked["topics"]},
        **{p: [e.row for e in index.person_episodes(p)] for p in asked["persons"]},
    }
    assert {k: v for k, v in got.items() if v} == {k: v for k, v in expected.items() if v}
    assert set(got) == set(asked["topics"]) | set(asked["persons"])
    assert empty == {}
    # entity_id_map_of, kg_nodes_naming, catalog_items_naming: no news read.
    assert _statements(seen) == ["SELECT", "DECLARE", "DECLARE"], seen
    assert sum(len(v) for v in expected.values()) > 10
    news_asked = changed_rows["news_only"] & set(asked["topics"] + asked["persons"])
    assert news_asked and not any(got[i] for i in news_asked)
