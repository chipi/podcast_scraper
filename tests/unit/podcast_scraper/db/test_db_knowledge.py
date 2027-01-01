"""Datasets, releases and links on the test database (corpus_0048): what a new release does to what
is stored, and what may be read. Every test rolls its transaction back."""

from __future__ import annotations

import importlib
import json
import logging
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pytest
from alembic import command
from sqlalchemy import create_engine, func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DBAPIError, IntegrityError

from podcast_scraper.db import (
    graph,
    intents,
    knowledge,
    knowledge_assess,
    knowledge_store as store,
    migrate,
)
from podcast_scraper.db.analyze import AnalyzeRefused
from podcast_scraper.db.corpus_entities import entity_row, reference_entity_row
from podcast_scraper.db.schema import (
    assertions,
    claims,
    corpus_revision,
    dataset_entities,
    dataset_identifiers,
    dataset_releases,
    dataset_show_changes,
    entities,
    entity_identifiers,
    item_nodes,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_cli import parse_knowledge_argv, run_knowledge_cli
from podcast_scraper.knowledge_data import DatasetSpec, Entity, Reader, Relationship, Release
from podcast_scraper.knowledge_types import NAME_PATTERN, registry
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_graph import Corpus

pytestmark = pytest.mark.unit

SPEC = DatasetSpec(
    "test",
    "catalogue",
    "Catalogue",
    "https://x.test/c",
    "https://x.test",
    "L",
    "",
    "C",
    authority="curator",
)
OTHER = replace(SPEC, dataset_id="other", title="Other")
TYPES = registry()


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


def _thing(
    key: str, label: str = "", entity_type: str = "security.technique", **fields: Any
) -> Entity:
    return Entity(key=key, scheme="test", entity_type=entity_type, label=label or key, **fields)


def _uses(a: str, b: str, **fields: Any) -> Relationship:
    return Relationship(key=f"{a}>{b}", type="security.uses", from_key=a, to_key=b, **fields)


A, B, C, D = (_thing(k) for k in ("a", "b", "c", "d"))


def _release(things: Any, uses: Any = (), day: int = 1) -> Release:
    when = datetime(2026, 1, day, tzinfo=timezone.utc)
    return Release(f"v{day}", when, tuple(things), tuple(uses))


def _load(
    conn: Connection,
    release: Release,
    raw: Optional[str] = None,
    spec: DatasetSpec = SPEC,
    **kw: Any,
) -> store.LoadReport:
    fetched = store.Fetched(
        (raw or repr(release)).encode(), spec.url, datetime(2026, 2, 1, tzinfo=timezone.utc)
    )
    return store.load_release(conn, spec, release, fetched, TYPES, **kw)


def _show(conn: Connection, value: str = "yes", spec: DatasetSpec = SPEC, **kw: Any) -> None:
    store.set_show(conn, spec.provider, spec.dataset_id, by="tester", show=value, **kw)


def _links_now(conn: Connection) -> set[str]:
    rows = conn.execute(
        select(assertions.c.external_key).where(assertions.c.until_ordinal.is_(None))
    )
    return set(rows.scalars())


def _count(conn: Connection, table: Any) -> int:
    return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


FIRST = _release([A, B, C, D], [_uses("a", "b"), _uses("a", "c"), _uses("a", "d"), _uses("b", "c")])


def test_the_same_file_twice_writes_nothing(conn: Connection) -> None:
    _load(conn, FIRST)
    before = [_count(conn, t) for t in (entities, claims, assertions, dataset_releases)]
    revision = conn.execute(select(corpus_revision.c.revision)).scalar_one()
    again = _load(conn, FIRST)
    assert again.unchanged and again.ordinal == 1
    assert [_count(conn, t) for t in (entities, claims, assertions, dataset_releases)] == before
    assert conn.execute(select(corpus_revision.c.revision)).scalar_one() == revision


def test_links_with_their_words_are_listed_once_shown(conn: Connection) -> None:
    proof = [{"quote": "a uses b", "document": "d", "date": "", "url": ""}]
    said = _uses("a", "b", props={"proof": proof, "checked": "yes"})
    _load(conn, _release([A, B, C, D], [said, _uses("a", "c")]))
    assert knowledge.facts(conn) == {"total": 0, "facts": []}
    _show(conn)
    got = knowledge.facts(conn, q="B")
    assert got["total"] == 1 and knowledge.facts(conn, q="c")["total"] == 0
    (fact,) = got["facts"]
    assert (fact["from"]["id"], fact["to"]["label"]) == ("object:test:a", "b")
    assert (fact["proof"], fact["checked"], fact["dataset"]) == (proof, "yes", "Catalogue")
    assert knowledge.facts(conn, offset=1)["facts"] == []
    _load(conn, _release([A, B, C, D], [_uses("a", "c")], day=2), allow_loss=True)
    assert knowledge.facts(conn)["total"] == 0


def test_a_better_reader_makes_a_new_release_of_the_same_file(conn: Connection) -> None:
    _load(conn, _release([A, B]), raw="the file")
    better = _release([replace(A, props={"more": "said"}), B], [_uses("a", "b")])
    report = _load(conn, better, raw="the file")
    assert (report.unchanged, report.ordinal) == (False, 2)
    assert (report.entities["changed"], report.relationships["added"]) == (1, 1)
    assert _load(conn, better, raw="the file").unchanged
    numbered = replace(
        better, entities=(replace(better.entities[0], identifiers=(("cve", "C"),)), B)
    )
    assert not _load(conn, numbered, raw="the file").unchanged
    assert _load(conn, numbered, raw="the file").unchanged


def test_a_feed_keeps_an_event_for_as_long_as_it_is_told(conn: Connection) -> None:
    feed = replace(SPEC, keeps=True, keep_days=30)
    old, new = (
        _thing(k, entity_type="event.disaster", props={"known_on": day})
        for k, day in (("old", "2025-12-01"), ("new", "2026-01-20"))
    )
    land = _thing("land", entity_type="country")
    hit = [Relationship(key=e, type="event.hit", from_key=e, to_key="land") for e in ("old", "new")]
    _load(conn, _release([old, new, land], hit), spec=feed)
    report = _load(conn, _release([B], day=2), spec=feed)
    assert (report.entities["gone"], report.relationships["gone"]) == (1, 1)
    now = select(dataset_entities.c.external_key).where(dataset_entities.c.until_ordinal.is_(None))
    assert set(conn.execute(now).scalars()) == {"new", "land", "b"} and _links_now(conn) == {"new"}


def test_a_number_that_two_claim_is_no_change_the_next_day(conn: Connection) -> None:
    both = [_thing(k, identifiers=(("cve", "CVE-1"),)) for k in ("a", "b")]
    assert _load(conn, _release(both)).skipped == {"public number two things claim": 1}
    assert _load(conn, _release(both)).unchanged


def test_other_bytes_with_the_same_things_write_nothing_for_a_feed(conn: Connection) -> None:
    feed = replace(SPEC, keeps=True)
    _load(conn, _release([A, B]), raw="at nine", spec=feed)
    assert _load(conn, _release([B]), raw="at ten", spec=feed).unchanged


def test_things_of_two_datasets_with_one_name_are_joined_as_a_hint(conn: Connection) -> None:
    rule = _thing("semi", "Semiconductors", "product", props={"aliases": ["Computer chips"]})
    _load(conn, _release([rule, _thing("twin", "computer chips", "product")]))
    _load(conn, _release([_thing("chips", "Computer Chips", "product"), D]), spec=OTHER)
    _show(conn)

    def joined(key: str) -> set[tuple[str, str]]:
        got = knowledge.neighbourhood(conn, f"object:test:{key}")
        assert got is not None
        return {(e["type"], e["to"]) for e in got["edges"]}

    assert joined("semi") == set()
    _show(conn, spec=OTHER)
    assert joined("semi") == {("same_name", "object:test:chips")}
    assert joined("chips") == {("same_name", f"object:test:{k}") for k in ("semi", "twin")}


def test_a_search_finds_what_a_person_types(conn: Connection) -> None:
    def report(key: str, label: str, day: str) -> Any:
        return _thing(key, label, "security.analysis", props={"published": day, "publisher": "Lab"})

    akira = {"description": "Hits hospitals in Japan. 50% off_ers."}
    _load(
        conn,
        _release(
            [
                _thing("akira", "Akira", "security.malware", props=akira),
                _thing("bear", "APT28", "security.group", props={"aliases": ["Fancy Bear"]}),
                _thing("lock", "LockBit", "security.malware"),
                report("old", "Akira ransomware", "2024-01-01"),
                report("new", "Inside Akira ransomware", "2026-01-01"),
                report("newer", "Akira ransomware again", "2026-02-01"),
                report("fancy", "Fancy Bear", "2020-01-01"),
            ]
        ),
    )
    assert knowledge.find(conn, "akira") == []
    _show(conn)

    def keys(q: str, **more: Any) -> list[str]:
        return [f["id"].rsplit(":", 1)[1] for f in knowledge.find(conn, q, **more)]

    # The thing before what is written about it, and of that the exact title, then the newest.
    assert keys("akira ransomware") == ["akira", "old", "newer", "new"]
    assert keys("fancy bear") == ["bear", "fancy"]
    # Words in any order, and in what is said of a thing.
    assert keys("ransomware inside") == ["new"]
    assert keys("hospitals akira") == ["akira"]
    assert keys("lab fancy") == ["fancy"]
    # Spaces and marks left out or put in, and a slip of the keys.
    assert keys("lock bit") == keys("Lock-Bit") == keys("lockbti") == ["lock"]
    assert [knowledge.find(conn, q)[0]["guess"] for q in ("lock bit", "lockbti")] == [False, True]
    # What a pattern would read as a sign is only itself.
    assert keys("50% off_ers") == ["akira"] and keys("5_% off") == []
    assert keys("--") == [] and keys("akira", entity_type="security.analysis", limit=1) == ["newer"]


def test_a_link_reaches_a_thing_of_another_dataset_once_that_is_stored(conn: Connection) -> None:
    by_id = Relationship(key="k1", type="security.uses", from_key="a", to_key="id:object:test:far")
    by_number = Relationship(
        key="k2", type="security.uses", from_key="a", to_key="number:cve:CVE-1"
    )
    mine = _release([A], [by_id, by_number])
    first = _load(conn, mine)
    assert first.skipped == {store.NOT_YET: 2} and _links_now(conn) == set()
    far = _thing("far", identifiers=(("cve", "CVE-1"),))
    _load(conn, _release([far]), spec=OTHER)
    again = _load(conn, mine)
    assert not again.unchanged and _links_now(conn) == {"k1", "k2"}
    assert _load(conn, mine).unchanged


def test_a_link_to_a_thing_of_the_wrong_kind_is_left_out_and_counted(conn: Connection) -> None:
    _load(conn, _release([_thing("far")]), spec=OTHER)
    link = Relationship(
        key="k", type="security.weakness_in", from_key="w", to_key="id:object:test:far"
    )
    report = _load(conn, _release([_thing("w", entity_type="security.weakness")], [link]))
    assert report.skipped == {
        "security.weakness_in from security.weakness to security.technique": 1
    }


def test_a_feed_of_the_latest_keeps_what_is_no_longer_in_it(conn: Connection) -> None:
    feed = replace(SPEC, keeps=True)
    one = _thing("a", identifiers=(("cve", "CVE-1"),))
    _load(conn, _release([one, B], [_uses("a", "b")]), spec=feed)
    report = _load(conn, _release([B, C], [_uses("b", "c")], day=2), spec=feed)
    assert (report.entities["gone"], report.relationships["gone"]) == (0, 0)
    assert _links_now(conn) == {"a>b", "b>c"}
    now = select(dataset_entities.c.external_key).where(dataset_entities.c.until_ordinal.is_(None))
    assert set(conn.execute(now).scalars()) == {"a", "b", "c"}
    kept = select(dataset_identifiers.c.value).where(dataset_identifiers.c.until_ordinal.is_(None))
    assert conn.execute(kept).scalars().all() == ["CVE-1"]


def test_a_gone_link_is_closed_not_deleted(conn: Connection) -> None:
    _load(conn, FIRST)
    report = _load(conn, _release([A, B, C, D], [*FIRST.relationships[:3], _uses("d", "b")], day=2))
    assert report.relationships == {"held": 4, "added": 1, "changed": 0, "gone": 1}
    assert _links_now(conn) == {"a>b", "a>c", "a>d", "d>b"}
    gone = conn.execute(
        select(assertions.c.first_ordinal, assertions.c.until_ordinal).where(
            assertions.c.external_key == "b>c"
        )
    ).one()
    assert tuple(gone) == (1, 2)


def test_a_changed_thing_keeps_what_was_said_before(conn: Connection) -> None:
    _load(conn, FIRST)
    renamed = replace(A, label="renamed", props={"description": "new"})
    report = _load(conn, _release([renamed, B, C, D], FIRST.relationships, day=2))
    assert report.entities["changed"] == 1
    said = conn.execute(
        select(dataset_entities.c.label, dataset_entities.c.until_ordinal)
        .where(dataset_entities.c.external_key == "a")
        .order_by(dataset_entities.c.first_ordinal)
    ).all()
    assert [tuple(r) for r in said] == [("a", 2), ("renamed", None)]


def test_a_truncated_release_is_refused_unless_confirmed(conn: Connection) -> None:
    _load(conn, FIRST)
    short = _release([A, B], [_uses("a", "b")], day=2)
    with pytest.raises(store.ReleaseRefused, match="2 of 4 current entities"):
        _load(conn, short)
    assert len(_links_now(conn)) == 4
    assert _load(conn, short, allow_loss=True).relationships["gone"] == 3


def test_an_older_release_is_refused_unless_asked_for(conn: Connection) -> None:
    _load(conn, _release(FIRST.entities, FIRST.relationships, day=5))
    older = _release(FIRST.entities, FIRST.relationships[:3], day=2)
    with pytest.raises(store.ReleaseRefused, match="older than the current one"):
        _load(conn, older)
    assert _load(conn, older, allow_older=True).ordinal == 2


@pytest.mark.parametrize(
    ("release", "says"),
    [
        (_release([_thing("a", entity_type="security.rumour")]), "no module declares the kind"),
        (_release([A, A]), "is in the release twice"),
        (_release([A], [_uses("a", "z")]), "a thing the release does not hold"),
        (_release([A, B], [replace(_uses("a", "b"), type="security.likes")]), "the link type"),
        (
            _release([A, B], [replace(_uses("a", "b"), type="security.weakness_in")]),
            "does not run from",
        ),
    ],
)
def test_a_release_is_whole_or_refused(conn: Connection, release: Release, says: str) -> None:
    before = _count(conn, entities)
    with pytest.raises(store.ReleaseRefused, match=says):
        _load(conn, release)
    assert _count(conn, entities) == before


def test_undo_restores_the_previous_release(conn: Connection) -> None:
    _load(conn, FIRST)
    _load(
        conn,
        _release([replace(A, label="renamed"), B, C, D], [_uses("d", "a")], 2),
        allow_loss=True,
    )
    assert store.undo_release(conn, SPEC.provider, SPEC.dataset_id) == 1
    assert _links_now(conn) == {k.key for k in FIRST.relationships}
    label = select(dataset_entities.c.label).where(
        dataset_entities.c.external_key == "a", dataset_entities.c.until_ordinal.is_(None)
    )
    assert conn.execute(label).scalar_one() == "a"


def test_a_bad_first_release_is_undone_and_the_dataset_starts_again(conn: Connection) -> None:
    _load(conn, FIRST)
    _show(conn)
    before = _count(conn, entities)
    assert store.undo_release(conn, SPEC.provider, SPEC.dataset_id) == 0
    assert _count(conn, dataset_entities) == 0 and _count(conn, assertions) == 0
    assert _count(conn, entities) == before - len(FIRST.entities)
    assert knowledge.find(conn, "a") == []
    with pytest.raises(store.ReleaseRefused, match="no release to take back"):
        store.undo_release(conn, SPEC.provider, SPEC.dataset_id)
    assert _load(conn, FIRST, raw="read again").ordinal == 1
    assert _links_now(conn) == {k.key for k in FIRST.relationships}


def test_an_undone_thing_that_another_dataset_links_to_is_taken_up_again(
    conn: Connection,
) -> None:
    x = _thing("x")
    _load(conn, _release([A], day=1))
    _load(conn, _release([A, x], day=2))
    o = replace(_thing("o"), scheme="other")
    held = Relationship(key="o>x", type="security.uses", from_key="o", to_key=f"id:{x.natural_id}")
    assert _load(conn, _release([o], [held]), spec=OTHER).relationships["added"] == 1
    store.undo_release(conn, SPEC.provider, SPEC.dataset_id)
    assert store.held_by_others(conn, _release([A, x], day=2)) == {}
    again = _load(conn, _release([A, replace(x, label="Its name")], day=2), raw="read again")
    assert again.entities["added"] == 1 and again.ordinal == 2
    named = select(entities.c.label).where(entities.c.natural_id == x.natural_id)
    assert conn.execute(named).scalar_one() == "Its name"


def test_one_thing_too_large_is_left_out_and_the_rest_is_loaded(conn: Connection) -> None:
    big = _thing("big", props={"description": "é" * 9_000})
    wide = replace(_uses("a", "b"), props={"proof": "x" * 20_000})
    big = replace(big, props={**big.props, "url": "https://x.test/big"})
    blank = _thing("blank", label=" ")
    links = [_uses("a", "big"), _uses("b", "a"), _uses("a", "blank"), wide]
    done = _load(conn, _release([A, B, big, blank], links))
    # The large one stays, without its longest text: one held before must not vanish as it grows.
    assert done.entities["held"] == 3 and done.relationships["held"] == 2
    assert done.skipped == {
        "longest text of a thing that carries more than 16384 bytes": 1,
        "link that carries more than 16384 bytes": 1,
        "thing without a label": 1,
        "link to a thing without a label": 1,
    }
    kept = select(dataset_entities.c.props).where(dataset_entities.c.external_key == "big")
    assert conn.execute(kept).scalar_one() == {"url": "https://x.test/big"}


def test_a_tuple_a_reader_wrote_is_no_change_at_the_next_load(conn: Connection) -> None:
    spec = replace(SPEC, keeps=True)
    place = _thing("t", props={"where": (1.5, 2.5)})
    assert _load(conn, _release([place]), spec=spec).ordinal == 1
    assert _load(conn, _release([place]), raw="other bytes", spec=spec).unchanged
    for bad in (datetime(2026, 1, 1), float("nan")):
        with pytest.raises(store.ReleaseRefused, match="not JSON"):
            _load(conn, _release([_thing("u", props={"when": bad})]))


def test_what_drops_out_of_a_feed_of_the_latest_takes_its_number_and_links_along(
    conn: Connection,
) -> None:
    spec = replace(SPEC, keeps=True, keep_days=30)
    old = _thing("e1", entity_type="event.disaster", props={"known_on": "2020-01-01"})
    old = replace(old, identifiers=(("glide", "G1"),))
    new = _thing("e2", entity_type="event.disaster", props={"known_on": "2026-01-30"})
    new = replace(new, identifiers=(("glide", "G2"),))
    place = _thing("p", entity_type="country")
    strikes = [
        Relationship(key=f"{e}>p", type="event.hit", from_key=e, to_key="p") for e in ("e1", "e2")
    ]
    _load(conn, _release([old, new, place], strikes), spec=spec)
    _load(conn, _release([new, place], strikes[1:]), raw="later", spec=spec)
    ri = dataset_identifiers
    current = select(ri.c.value).where(ri.c.until_ordinal.is_(None))
    assert set(conn.execute(current).scalars()) == {"G2"}
    assert _links_now(conn) == {"e2>p"}
    # A place that dropped out is no event and stays, and so does the link to it.
    _load(conn, _release([new], []), raw="later still", spec=spec)
    assert _links_now(conn) == {"e2>p"}
    # A thing stated again without its number gives the number up.
    _load(conn, _release([replace(new, identifiers=())], []), raw="no number", spec=spec)
    assert set(conn.execute(current).scalars()) == set()


def test_a_property_that_no_type_declares_is_kept_and_counted(conn: Connection) -> None:
    """A publisher adds a field overnight. The load is not refused over it: the value is kept,
    no surface shows it, and the load says how many state it, until a module declares it."""
    odd = _thing("t1", props={"description": "known", "odd": "x", "platforms": ["Linux"]})
    other = _thing("t2", props={"odd": "y", "first_seen": "last spring", "platforms": "Linux"})
    link = _uses("t1", "t2", props={"description": "how", "strange": 1})
    report = _load(conn, _release([odd, other], [link]))
    assert report.undeclared == {"security.technique.odd": 2, "security.uses.strange": 1}
    assert report.as_dict()["undeclared"] == report.undeclared
    # A value that is not of the kind its property declares is kept as the source gives it, and
    # counted: a word where a day is meant, a text where a list is.
    assert report.unfit == {
        "security.technique.first_seen": 1,
        "security.technique.platforms": 1,
    }
    kept = conn.execute(
        select(dataset_entities.c.props).where(dataset_entities.c.label == "t1")
    ).scalar_one()
    assert kept["odd"] == "x"
    _show(conn)
    assessed = knowledge_assess.assess(conn, SPEC.provider, SPEC.dataset_id)
    assert assessed["release"]["properties_not_declared"] == report.undeclared
    assert assessed["release"]["values_not_of_their_kind"] == report.unfit
    # What every type declares, and what the core declares for any type, is not counted.
    plain = _release([A, B], [_uses("a", "b")], day=2)
    assert _load(conn, plain, raw="plain", allow_loss=True).undeclared == {}


def test_a_dataset_nobody_cleared_serves_nothing(conn: Connection) -> None:
    _load(conn, FIRST)
    assert knowledge.find(conn, "a b") == [] and knowledge.find(conn, "a") == []
    assert knowledge.neighbourhood(conn, A.natural_id) is None
    assert intents.entities_by_natural_ids(conn, [A.natural_id]) == []
    assert A.natural_id not in intents.shown_labels_by_type(conn, ["object"])
    assert intents.shown_labels_of(conn, [A.natural_id], viewer=Viewer.ADMIN) == {}
    _show(conn)
    assert [t["id"] for t in knowledge.find(conn, "a")] == [A.natural_id]
    _show(conn, "no")
    assert knowledge.neighbourhood(conn, A.natural_id) is None


def test_a_link_only_a_hidden_dataset_states_is_not_served(conn: Connection) -> None:
    _load(conn, FIRST)
    _load(conn, _release([A, B, C, D], [_uses("d", "a")]), spec=OTHER)
    _show(conn)
    found = knowledge.neighbourhood(conn, A.natural_id)
    assert found is not None and len(found["edges"]) == 3
    _show(conn, spec=OTHER)
    both = knowledge.neighbourhood(conn, A.natural_id)
    assert both is not None and len(both["edges"]) == 4
    assert [s["dataset"] for s in both["nodes"][0]["sources"]] == ["Catalogue", "Other"]


def test_a_condition_travels_with_the_source(conn: Connection) -> None:
    _load(conn, FIRST)
    _show(conn, "conditional", basis="name the publisher")
    found = knowledge.neighbourhood(conn, A.natural_id)
    assert found is not None
    assert found["edges"][0]["sources"][0]["condition"] == "name the publisher"


def test_every_change_of_show_is_logged_and_the_log_is_never_changed(conn: Connection) -> None:
    _load(conn, FIRST)
    _show(conn, "yes", basis="the terms, read")
    _show(conn, "no")
    assert [(b and b["show"], a["show"], by) for b, a, by in _log(conn)][1:] == [
        ("to_verify", "yes", "tester"),
        ("yes", "no", "tester"),
    ]
    with pytest.raises(DBAPIError, match="is a log"), conn.begin_nested():
        conn.execute(text("UPDATE corpus.dataset_show_changes SET changed_by = 'x'"))
    with pytest.raises(store.ReleaseRefused, match="names who made it"):
        store.set_show(conn, SPEC.provider, SPEC.dataset_id, by=" ", show="yes")


def _log(conn: Connection) -> list[tuple[Any, Any, str]]:
    log = dataset_show_changes.c
    rows = conn.execute(select(log.before, log.after, log.changed_by).order_by(log.change_id))
    return [tuple(r) for r in rows]


def test_a_write_past_the_function_is_logged_too(conn: Connection) -> None:
    _load(conn, FIRST)
    conn.execute(text("UPDATE corpus.datasets SET show = 'yes'"))
    before, after, by = _log(conn)[-1]
    assert (before["show"], after["show"]) == ("to_verify", "yes")
    assert by == conn.execute(text("SELECT current_user")).scalar_one()


def test_a_load_states_no_licence_and_shows_nothing(conn: Connection) -> None:
    _load(conn, FIRST)
    ((before, after, _),) = _log(conn)
    assert before is None
    assert after == {
        "show": "to_verify",
        "show_basis": None,
        "licence": None,
        "licence_url": None,
        "credit_text": "C",
    }


def test_a_basis_can_be_cleared(conn: Connection) -> None:
    _load(conn, FIRST)
    _show(conn, basis="read")
    _show(conn)
    assert _log(conn)[-1][1]["show_basis"] == "read"
    _show(conn, basis="")
    assert _log(conn)[-1][1]["show_basis"] is None


def test_a_dataset_can_be_removed_after_it_was_shown_and_its_log_stays(conn: Connection) -> None:
    _load(conn, _release([A]))
    _show(conn)
    for table in ("dataset_entities", "dataset_releases", "datasets"):
        conn.execute(text(f"DELETE FROM corpus.{table}"))  # nosec B608
    before, after, _ = _log(conn)[-1]
    assert len(_log(conn)) == 3
    assert before["show"] == "yes" and after is None


def test_the_log_takes_no_row_but_its_triggers(conn: Connection) -> None:
    forged = "INSERT INTO corpus.dataset_show_changes (provider, dataset_id, after, changed_by)"
    with pytest.raises(DBAPIError, match="only its trigger writes it"):
        conn.execute(text(f"{forged} VALUES ('test', 'catalogue', '{{}}', 'someone')"))


def _named_by_an_item(conn: Connection, thing: Entity, label: str) -> Corpus:
    """A corpus whose first item, served, names ``thing`` by the id a dataset gives it."""
    corpus = Corpus(conn)
    item = corpus.items["1"][0]
    # As a row from before the guard on these ids.
    conn.execute(text("SELECT set_config('podcast.reference_load', 'on', true)"))
    row = {**reference_entity_row(thing.natural_id, label), "entity_type": None}
    conn.execute(pg_insert(entities).values(row).on_conflict_do_nothing())
    conn.execute(text("SELECT set_config('podcast.reference_load', '', true)"))
    entity = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == thing.natural_id)
    ).scalar_one()
    corpus.e[thing.natural_id] = entity
    corpus.mention(item, thing.natural_id)
    conn.execute(
        insert(item_nodes).values(
            item_id=item, entity_id=entity, position=90, props={"label": label}
        )
    )
    return corpus


def _served_as(conn: Connection, corpus: Corpus, thing: Entity) -> set[str]:
    """The readers that give ``thing`` out because an item names it."""
    item, entity, written = corpus.items["1"][0], corpus.e[thing.natural_id], thing.natural_id
    found = {
        "graph items": written
        in {n["id"] for n in graph.slice_items(conn, ["episode:1"], viewer=Viewer.ADMIN)["nodes"]},
        "graph seed": bool(
            graph.slice_neighbourhood(conn, written, "node.items", viewer=Viewer.ADMIN)["nodes"]
        ),
        "carried": bool(graph.carried_by(conn, [written], viewer=Viewer.ADMIN)),
        "label": bool(intents.shown_label(conn, [entity])),
        "labels": bool(intents.shown_labels_of(conn, [written], viewer=Viewer.ADMIN)),
        "row": bool(intents.entities_by_natural_ids(conn, [written])),
        "item": written in {r["natural_id"] for r in intents.item_entities_of(conn, [item])},
    }
    return {name for name, there in found.items() if there}


def test_an_item_does_not_serve_a_datasets_thing(conn: Connection) -> None:
    own = _thing("own")
    corpus = _named_by_an_item(conn, own, "Own")
    everywhere = _served_as(conn, corpus, own)
    assert len(everywhere) == 7, everywhere
    _load(conn, FIRST)
    corpus.e[A.natural_id] = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == A.natural_id)
    ).scalar_one()
    corpus.mention(corpus.items["1"][0], A.natural_id)
    assert _served_as(conn, corpus, A) == set()
    assert _served_as(conn, corpus, own) == everywhere


def test_a_load_never_takes_a_thing_from_an_item(conn: Connection) -> None:
    _named_by_an_item(conn, A, "As the item says")
    with pytest.raises(
        store.ReleaseRefused,
        match="object:test:a; 1 items name them, such as episode:1. `knowledge held` lists "
        "them all; a data migration moves the rows",
    ):
        _load(conn, FIRST)
    assert _count(conn, dataset_entities) == 0
    assert store.held_by_others(conn, FIRST) == {A.natural_id: ["episode:1"]}


def test_a_load_leaves_the_door_shut_behind_it(conn: Connection) -> None:
    _load(conn, FIRST)
    assert store.held_by_others(conn, FIRST) == {}
    with pytest.raises(IntegrityError, match="only a dataset gives"):
        conn.execute(insert(entities).values(**reference_entity_row("object:test:z", "Z")))


def _planned(conn: Connection, table: str) -> int:
    size = "SELECT reltuples FROM pg_class WHERE oid = CAST(:t AS regclass)"
    return int(conn.execute(text(size), {"t": f"corpus.{table}"}).scalar_one())


def test_a_load_and_an_undo_leave_the_planner_the_size_of_the_tables(conn: Connection) -> None:
    for things, change in (
        (4, lambda: _load(conn, FIRST)),
        (
            5,
            lambda: _load(
                conn, _release([*FIRST.entities, _thing("e")], FIRST.relationships, day=2)
            ),
        ),
        (4, lambda: store.undo_release(conn, SPEC.provider, SPEC.dataset_id)),
    ):
        change()
        assert (_planned(conn, "dataset_entities"), _planned(conn, "entities")) == (things, things)


@pytest.mark.parametrize(
    "change",
    [
        lambda c: _load(c, _release(FIRST.entities, FIRST.relationships, day=2)),
        lambda c: store.undo_release(c, SPEC.provider, SPEC.dataset_id),
    ],
)
def test_a_role_that_cannot_analyze_is_refused_before_it_writes(
    conn: Connection, change: Any
) -> None:
    _load(conn, FIRST)
    conn.execute(text("CREATE ROLE knowledge_nomaintain NOLOGIN"))
    conn.execute(text("GRANT USAGE ON SCHEMA corpus TO knowledge_nomaintain"))
    grant = "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA corpus"
    conn.execute(text(f"{grant} TO knowledge_nomaintain"))
    conn.execute(text("SET LOCAL ROLE knowledge_nomaintain"))
    with pytest.raises(AnalyzeRefused, match="corpus.entities"):
        change(conn)


def test_a_load_is_refused_while_an_item_points_at_a_datasets_thing(conn: Connection) -> None:
    _load(conn, FIRST)
    corpus = Corpus(conn)
    corpus.e[A.natural_id] = conn.execute(
        select(entities.c.entity_id).where(entities.c.natural_id == A.natural_id)
    ).scalar_one()
    corpus.mention(corpus.items["1"][0], A.natural_id)
    with pytest.raises(store.ReleaseRefused, match="object:test:a item_entities.entity_id"):
        _load(conn, _release(FIRST.entities, FIRST.relationships, day=2))


def test_the_command_lists_what_holds_an_id(
    url: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    engine = create_engine(normalize_url(url))
    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: engine)
    # It only reads, and asks as a reader does.
    monkeypatch.setattr("podcast_scraper.db.engines.corpus_ro_engine", lambda: engine)
    reader = Reader(read=lambda raw: FIRST)
    monkeypatch.setattr("podcast_scraper.knowledge_cli.known", lambda: {"c": (reader, SPEC)})
    file = tmp_path / "c.json"
    file.write_text("{}")
    args = parse_knowledge_argv(["held", "c", "--file", str(file)])
    log = logging.getLogger("test")
    try:
        assert run_knowledge_cli(args, log) == 0
        assert json.loads(capsys.readouterr().out) == {}
        with engine.begin() as c:
            c.execute(text("SELECT set_config('podcast.reference_load', 'on', true)"))
            c.execute(insert(entities).values(**reference_entity_row(B.natural_id, "B")))
        assert run_knowledge_cli(args, log) == 0
        # A row that no item names holds nothing: a load takes it up.
        assert json.loads(capsys.readouterr().out) == {}
    finally:
        with engine.begin() as c:
            c.execute(text("DELETE FROM corpus.entities WHERE natural_id LIKE 'object:test:%'"))
        engine.dispose()


def test_a_change_of_show_leaves_the_callers_wait_as_it_was(conn: Connection) -> None:
    _load(conn, FIRST)
    conn.execute(text("SET LOCAL lock_timeout = '7s'"))
    _show(conn)
    assert conn.execute(text("SHOW lock_timeout")).scalar_one() == "7s"


def test_undo_gives_a_thing_an_item_names_the_items_label(conn: Connection) -> None:
    _load(conn, FIRST)
    new = _thing("new", label="The dataset's words")
    _load(conn, _release([*FIRST.entities, new], FIRST.relationships, day=2))
    corpus = _named_by_an_item(conn, new, "The item's words")
    store.undo_release(conn, SPEC.provider, SPEC.dataset_id)
    assert intents.shown_label(conn, [corpus.e[new.natural_id]]) == {
        corpus.e[new.natural_id]: "The item's words"
    }
    assert _kind(conn, new) is None


def test_undo_leaves_the_written_id_where_no_item_wrote_a_label(conn: Connection) -> None:
    _load(conn, FIRST)
    new = _thing("new", label="The dataset's words")
    _load(conn, _release([*FIRST.entities, new], FIRST.relationships, day=2))
    corpus = _named_by_an_item(conn, new, "x")
    conn.execute(update(item_nodes).values(props={}))
    store.undo_release(conn, SPEC.provider, SPEC.dataset_id)
    entity = corpus.e[new.natural_id]
    assert intents.shown_label(conn, [entity]) == {entity: new.natural_id}


def test_a_release_without_a_version_is_refused(conn: Connection) -> None:
    with pytest.raises(store.ReleaseRefused, match="version"):
        _load(conn, replace(FIRST, version=" "))


@pytest.fixture
def two(url: str) -> Iterator[tuple[Connection, Connection]]:  # noqa: F811
    """Two sessions over two stored datasets, taken away after."""
    engine = create_engine(normalize_url(url))
    try:
        with engine.begin() as c:
            _load(c, FIRST)
            _load(c, FIRST, spec=OTHER)
            _load(c, _release(FIRST.entities, day=2), spec=OTHER, allow_loss=True)
        with engine.connect() as one, engine.connect() as other:
            yield one, other
            one.rollback()
            other.rollback()
    finally:
        with engine.begin() as c:
            for table in (
                "assertions",
                "claims",
                "dataset_identifiers",
                "dataset_entities",
                "dataset_releases",
                "datasets",
            ):
                c.execute(text(f"DELETE FROM corpus.{table}"))  # nosec B608
            c.execute(text("DELETE FROM corpus.entities WHERE natural_id LIKE 'object:test:%'"))
        engine.dispose()


def test_a_load_and_an_undo_wait_for_each_other(two: tuple[Connection, Connection]) -> None:
    one, other = two
    _load(one, _release(FIRST.entities, day=3), allow_loss=True)
    for write in (
        lambda: _load(other, _release(FIRST.entities, day=4), spec=OTHER),
        lambda: store.undo_release(other, OTHER.provider, OTHER.dataset_id),
    ):
        other.execute(text("SET LOCAL lock_timeout = '100ms'"))
        with pytest.raises(DBAPIError, match="lock timeout"):
            write()
        other.rollback()
    one.rollback()
    assert store.undo_release(other, OTHER.provider, OTHER.dataset_id) == 1


def test_a_dataset_is_hidden_at_once_while_another_loads(
    two: tuple[Connection, Connection], monkeypatch: pytest.MonkeyPatch
) -> None:
    one, other = two
    monkeypatch.setattr(store, "SHOW_WAIT", "100ms")
    # What a long load holds while it runs: its lock and its dataset's row.
    store._lock(one)
    store._known(one, SPEC.provider, SPEC.dataset_id)
    _show(other, "no", spec=OTHER)
    other.rollback()
    with pytest.raises(store.ReleaseRefused, match="being loaded or undone"):
        _show(other, "no")


def _kind(conn: Connection, thing: Entity) -> Optional[str]:
    return conn.execute(
        select(entities.c.entity_type).where(entities.c.natural_id == thing.natural_id)
    ).scalar_one()


def test_a_kind_follows_what_is_stated_now(conn: Connection) -> None:
    _load(conn, FIRST)
    assert _kind(conn, D) == "security.technique"
    _load(conn, _release([A, B, C], FIRST.relationships[:2], day=2), allow_loss=True)
    assert _kind(conn, D) is None
    assert intents.entities_by_natural_ids(conn, [D.natural_id]) == []
    store.undo_release(conn, SPEC.provider, SPEC.dataset_id)
    assert _kind(conn, D) == "security.technique"


def test_a_thing_no_dataset_states_is_read_as_before_whatever_its_kind(conn: Connection) -> None:
    for natural_id, kind in (("object:own-1", None), ("object:own-2", "product")):
        conn.execute(insert(entities).values(**entity_row(natural_id, "Own"), entity_type=kind))
    ids = ["object:own-1", "object:own-2"]
    assert {e["natural_id"] for e in intents.entities_by_natural_ids(conn, ids)} == set(ids)
    assert set(ids) <= set(intents.shown_labels_by_type(conn, ["object"]))
    assert set(intents.shown_labels_of(conn, ids, viewer=Viewer.ADMIN)) == set(ids)


def test_undo_takes_only_what_its_release_introduced(conn: Connection) -> None:
    _load(conn, FIRST)
    ends = conn.execute(select(entities.c.entity_id).order_by(entities.c.entity_id.desc()).limit(2))
    b, a = ends.scalars()
    # A link no dataset states, as a later writer or a person's decision may leave one.
    conn.execute(insert(claims).values(from_id=a, type="security.targets", to_id=b))
    new, named = _thing("new"), _thing("named")
    _load(
        conn,
        _release([*FIRST.entities, new, named], [*FIRST.relationships, _uses("a", "new")], day=2),
    )
    _load(conn, _release([named]), spec=OTHER)
    store.undo_release(conn, SPEC.provider, SPEC.dataset_id)
    kept = set(conn.execute(select(entities.c.natural_id)).scalars())
    assert new.natural_id not in kept and named.natural_id in kept
    types = conn.execute(select(claims.c.type, func.count()).group_by(claims.c.type)).all()
    assert {t: n for t, n in types} == {"security.targets": 1, "security.uses": 4}


def test_neighbours_are_capped_by_kind_and_the_rest_counted(conn: Connection) -> None:
    many = [_thing(f"t{n:02}") for n in range(5)]
    worm = _thing("worm", entity_type="security.malware")
    _load(conn, _release([A, worm, *many], [_uses("a", t.key) for t in (worm, *many)]))
    _show(conn)
    found = knowledge.neighbourhood(conn, A.natural_id, per_group=2)
    assert found is not None
    assert {n["label"] for n in found["nodes"]} == {"a", "worm", "t00", "t01"}
    assert found["left"] == [
        {"type": "security.uses", "way": "out", "entity_type": "security.technique", "count": 3}
    ]


def test_things_with_one_number_meet_across_datasets(conn: Connection) -> None:
    number = (("mitre-attack", "T9999"),)
    _load(conn, _release([replace(A, identifiers=number), B]))
    _load(conn, _release([_thing("x", identifiers=number)]), spec=OTHER)
    _show(conn)
    alone = knowledge.neighbourhood(conn, A.natural_id)
    assert alone is not None and alone["edges"] == []
    _show(conn, spec=OTHER)
    found = knowledge.neighbourhood(conn, A.natural_id)
    assert found is not None
    assert [(e["type"], e["to"]) for e in found["edges"]] == [("same_number", "object:test:x")]
    assert {t["id"] for t in knowledge.find(conn, "t9999")} == {A.natural_id, "object:test:x"}


def test_a_number_only_a_hidden_dataset_gives_finds_nothing(conn: Connection) -> None:
    _load(conn, _release([A, B]))
    _load(conn, _release([replace(A, identifiers=(("cve", "CVE-1999-1"),))]), spec=OTHER)
    _show(conn)
    assert knowledge.find(conn, "CVE-1999-1") == []
    _show(conn, spec=OTHER)
    assert [t["id"] for t in knowledge.find(conn, "CVE-1999-1")] == [A.natural_id]


def test_a_number_two_things_claim_goes_to_neither(conn: Connection) -> None:
    number = (("mitre-attack", "T9998"),)
    report = _load(conn, _release([replace(A, identifiers=number), replace(B, identifiers=number)]))
    assert report.skipped == {"public number two things claim": 1}
    _show(conn)
    assert knowledge.find(conn, "T9998") == []


def test_a_number_moves_to_the_thing_that_holds_it_now(conn: Connection) -> None:
    number = (("mitre-attack", "T9997"),)
    _load(conn, _release([replace(A, identifiers=number), B]))
    _load(conn, _release([replace(A, retired=True), replace(B, identifiers=number)], day=2))
    _show(conn)
    assert [t["id"] for t in knowledge.find(conn, "T9997")] == [B.natural_id]


def test_equal_names_stay_two_things(conn: Connection) -> None:
    _load(conn, _release([_thing("a", "Code signing"), _thing("b", "Code signing")]))
    _show(conn)
    assert len(knowledge.find(conn, "code signing")) == 2


def test_a_release_writes_no_identifier_of_the_identity_build(conn: Connection) -> None:
    """Its public numbers go to ``dataset_identifiers``. What the rows it adds to ``entities``
    do to a build's input hash is the build's to say: that is not tested here."""
    before = _count(conn, entity_identifiers)
    _load(conn, _release([replace(A, identifiers=(("mitre-attack", "T9996"),))]))
    assert _count(conn, entity_identifiers) == before


def test_a_search_word_is_text_not_a_pattern(conn: Connection) -> None:
    _load(conn, _release([_thing("a", "100% cover"), _thing("b", "100 covers")]))
    _show(conn)
    assert [t["label"] for t in knowledge.find(conn, "100%")] == ["100% cover"]


def test_the_database_refuses_a_link_to_itself_and_a_reference_without_a_release(
    conn: Connection,
) -> None:
    _load(conn, FIRST)
    with pytest.raises(IntegrityError, match="claims_distinct_check"), conn.begin_nested():
        conn.execute(text("UPDATE corpus.claims SET to_id = from_id"))
    with pytest.raises(IntegrityError, match="assertions_first_fkey"), conn.begin_nested():
        conn.execute(text("UPDATE corpus.assertions SET first_ordinal = 9"))


def test_the_downgrade_refuses_while_a_dataset_is_stored(url: str) -> None:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as c:
        config = migrate._config("corpus", c)
        try:
            c.execute(
                text(
                    "INSERT INTO corpus.datasets (provider, dataset_id, title) VALUES ('t','d','T')"
                )
            )
            c.commit()
            with pytest.raises(RuntimeError, match="datasets holds 1 row"):
                command.downgrade(config, "corpus_0047_identity_decisions")
            c.rollback()
            c.execute(text("DELETE FROM corpus.datasets WHERE provider = 't'"))
            c.commit()
            # A person's word on two entities is a record too: it is not dropped with the table.
            said = "INSERT INTO corpus.entity_same_decisions (a, b, kind, reviewer) "
            c.execute(text(said + "VALUES ('object:t:A', 'object:t:b', 'same', 'ann')"))
            c.commit()
            with pytest.raises(RuntimeError, match="entity_same_decisions holds 1 row"):
                command.downgrade(config, "corpus_0047_identity_decisions")
            c.rollback()
            c.execute(text("DELETE FROM corpus.entity_same_decisions"))
            c.commit()
            # One that stopped half way can be run again.
            c.execute(text("DROP TABLE corpus.assertions"))
            c.execute(text("ALTER TABLE corpus.entities DROP COLUMN entity_type"))
            c.commit()
            command.downgrade(config, "corpus_0047_identity_decisions")
            c.commit()
            assert c.execute(text("SELECT to_regclass('corpus.claims')")).scalar() is None
            for gone in ("entity_same", "entity_same_decisions"):
                there = text("SELECT to_regclass(:name)")
                assert c.execute(there, {"name": f"corpus.{gone}"}).scalar() is None
            left = "SELECT count(*) FROM pg_proc WHERE proname = ANY(:n)"
            names = ["dataset_show_changes_refuse", "datasets_log_show"]
            names += ["entities_reference_id", "entities_reference_alone"]
            assert c.execute(text(left), {"n": names}).scalar() == 0
            left = "SELECT count(*) FROM pg_trigger WHERE tgname LIKE 'entities_reference%'"
            assert c.execute(text(left)).scalar() == 0
        finally:
            c.rollback()
            command.upgrade(config, "head")
            c.execute(text("DELETE FROM corpus.datasets WHERE provider = 't'"))
            c.commit()
    engine.dispose()


def test_the_migration_holds_the_registrys_name_pattern() -> None:
    module = importlib.import_module(
        "podcast_scraper.db.migrations_corpus.versions.corpus_0048_reference_knowledge"
    )
    assert module._NAME == NAME_PATTERN


def test_the_commands_that_only_read_ask_as_a_reader_does(
    url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    engine = create_engine(normalize_url(url))
    monkeypatch.setattr("podcast_scraper.db.engines.corpus_ro_engine", lambda: engine)

    def never() -> None:
        raise AssertionError("a command that only reads opened the pipeline's engine")

    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", never)
    log = logging.getLogger("test")
    try:
        with engine.begin() as c:
            _load(c, _release([_thing("g", "Turla", "security.group")]))
            _show(c)
            _load(c, _release([_thing("h", "TURLA", "security.group")]), spec=OTHER)
            _show(c, spec=OTHER)
        assert run_knowledge_cli(parse_knowledge_argv(["list"]), log) == 0
        assert [d["title"] for d in json.loads(capsys.readouterr().out)] == ["Catalogue", "Other"]
        assert run_knowledge_cli(parse_knowledge_argv(["joins"]), log) == 0
        assert json.loads(capsys.readouterr().out)["by_rule"] == {"name": 1}
        assert run_knowledge_cli(parse_knowledge_argv(["joins", "--evidence"]), log) == 0
        (entry,) = json.loads(capsys.readouterr().out)["groups"]
        assert entry["source"] == "alias" and entry["entity_type"] == "security.group"
        # Storing them and a person's word write, with the pipeline's rights.
        monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: engine)
        monkeypatch.setattr(
            "podcast_scraper.knowledge_cli.known", lambda: {"c": (None, SPEC), "o": (None, OTHER)}
        )

        def said(*argv: str) -> tuple[int, Any]:
            code = run_knowledge_cli(parse_knowledge_argv(["same", *argv]), log)
            got = capsys.readouterr()
            return code, json.loads(got.out) if got.out else got.err

        g, h = "object:test:g", "object:test:h"
        code, stored = said("rebuild")
        assert code == 0 and (stored["sets"], stored["entities_in_them"]) == (1, 2)
        with engine.connect() as c:
            assert [t["id"] for t in knowledge.find(c, "turla")] == [g]
        code, apart = said("apart", g, h, "--by", "ann", "--reason", "two groups")
        assert code == 0 and apart["decision"]["kind"] == "apart" and apart["stored"]["sets"] == 0
        code, standing = said("decisions")
        assert code == 0 and [(d["kind"], d["reason"]) for d in standing] == [
            ("apart", "two groups")
        ]
        code, back = said("withdraw", g, h, "--by", "ann")
        assert code == 0 and back["decision"] == {"withdrawn": True} and back["stored"]["sets"] == 1
        assert said("join", g, "--by", "ann")[0] == 2 and said("join", g, h)[0] == 2
        code, why = said("join", g, "object:test:nobody", "--by", "ann")
        assert code == 1 and "no such entity" in why
    finally:
        with engine.begin() as c:
            for table in (
                "dataset_entities",
                "dataset_releases",
                "datasets",
                "entity_same",
                "entity_same_decisions",
            ):
                c.execute(text(f"DELETE FROM corpus.{table}"))  # nosec B608
            c.execute(text("DELETE FROM corpus.entities WHERE natural_id LIKE 'object:test:%'"))
        engine.dispose()


def test_a_dataset_whose_reader_is_gone_can_still_be_hidden(
    url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]  # noqa: F811
) -> None:
    engine = create_engine(normalize_url(url))
    monkeypatch.setattr("podcast_scraper.db.engines.pipeline_rw_engine", lambda: engine)
    log = logging.getLogger("test")
    try:
        with engine.begin() as c:
            _load(c, _release([A]))
            _show(c)
        args = parse_knowledge_argv(["show", "test/catalogue", "no", "--by", "tester"])
        assert run_knowledge_cli(args, log) == 0
        after = json.loads(capsys.readouterr().out)
        assert (after["show"], after["licence"]) == ("no", None)
        assert run_knowledge_cli(parse_knowledge_argv(["load", "test/catalogue"]), log) == 2
        assert run_knowledge_cli(parse_knowledge_argv(["undo", "test/nothing"]), log) == 1
    finally:
        with engine.begin() as c:
            for table in ("dataset_entities", "dataset_releases", "datasets"):
                c.execute(text(f"DELETE FROM corpus.{table}"))  # nosec B608
            c.execute(text("DELETE FROM corpus.entities WHERE natural_id LIKE 'object:test:%'"))
        engine.dispose()


def test_a_thing_is_found_by_its_public_number_only_while_its_dataset_is_shown(
    conn: Connection,
) -> None:
    report = _thing("r", "A report", identifiers=(("url", "lab.test/a"),))
    _load(conn, _release([report, _thing("s", identifiers=(("url", "lab.test/b"),))]))
    assert knowledge.numbered(conn, "url", "lab.test/a") is None
    _show(conn, licence="CC0")
    assert knowledge.numbered(conn, "url", "lab.test/a") == {
        "id": "object:test:r",
        "label": "A report",
        "dataset": "Catalogue",
        "licence": "CC0",
        "licence_url": None,
        "credit": "C",
    }
    assert knowledge.numbered(conn, "cve", "lab.test/a") is None
    _load(conn, _release([_thing("s", identifiers=(("url", "lab.test/b"),))]), allow_loss=True)
    assert knowledge.numbered(conn, "url", "lab.test/a") is None


def test_a_source_asserts_only_what_it_has_authority_for(conn: Connection) -> None:
    """Entities need none: that something exists is no assertion about the world."""
    stated = _release([A, B, C], [_uses("a", "b"), _uses("b", "c")])
    none = replace(SPEC, dataset_id="talk", authority="")
    done = _load(conn, stated, spec=none)
    assert done.entities["held"] == 3 and done.relationships["held"] == 0
    assert done.skipped == {store.NO_AUTHORITY: 2}
    replaced = Relationship(key="a>c", type="replaced_by", from_key="a", to_key="c")
    narrow = replace(SPEC, dataset_id="narrow", asserts=frozenset({"replaced_by"}))
    done = _load(conn, _release([A, B, C], [_uses("a", "b"), replaced]), spec=narrow)
    assert done.relationships["held"] == 1 and done.skipped == {store.NOT_ITS_TO_ASSERT: 1}
    assert _load(conn, stated).relationships["held"] == 2


def test_a_release_says_which_mapping_read_it_and_under_which_ontology(conn: Connection) -> None:
    fetched = store.Fetched(b"x", SPEC.url, datetime(2026, 2, 1, tzinfo=timezone.utc), "7")
    store.load_release(conn, SPEC, _release([A]), fetched, TYPES)
    _show(conn)
    (listed,) = knowledge.dataset_list(conn)
    assert listed["release"]["mapping_version"] == "7"
    assert listed["release"]["ontology_version"] == TYPES.version
    assert TYPES.version.startswith("core/") and "security/" in TYPES.version


def test_the_same_key_under_another_scheme_is_another_entity(conn: Connection) -> None:
    """A reader that changes how it names an entity states another one: the old is closed."""
    _load(conn, _release([A, B]))
    moved = replace(A, scheme="other")
    done = _load(conn, _release([moved, B], day=2), raw="again")
    assert done.entities == {"held": 2, "added": 0, "changed": 1, "gone": 0}
    rt = dataset_entities
    now = select(entities.c.natural_id).join(rt, rt.c.entity_id == entities.c.entity_id)
    now = now.where(rt.c.external_key == "a", rt.c.until_ordinal.is_(None))
    assert list(conn.execute(now).scalars()) == ["object:other:a"]


def test_what_a_source_may_no_longer_assert_is_closed_whatever_its_file_keeps(
    conn: Connection,
) -> None:
    """The right to assert is the source's declaration, not its file's: narrowing it closes what
    is stored, for a source that keeps what its file leaves out and for one that does not, and the
    loss is not taken for a damaged file."""
    replaced = Relationship(key="a>c", type="replaced_by", from_key="a", to_key="c")
    stated = _release([A, B, C], [_uses("a", "b"), replaced])
    for keeps in (True, False):
        spec = replace(SPEC, dataset_id=f"keeps-{keeps}", keeps=keeps)
        assert _load(conn, stated, spec=spec).relationships["held"] == 2
        narrow = replace(spec, asserts=frozenset({"replaced_by"}))
        done = _load(conn, stated, spec=narrow)
        assert not done.unchanged and done.relationships == {
            "held": 1,
            "added": 0,
            "changed": 0,
            "gone": 1,
        }
        none = replace(spec, authority="")
        done = _load(conn, stated, spec=none)
        assert done.relationships["held"] == 0 and done.relationships["gone"] == 1
        assert done.entities["held"] == 3
