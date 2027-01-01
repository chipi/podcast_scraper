"""From an event to who is stated to depend on what it bears on, on the test database. Every test
rolls its transaction back."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import date, datetime, timezone
from typing import Any

import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Connection

from podcast_scraper.db import exposure, knowledge_assess, knowledge_same as same
from podcast_scraper.db.corpus_entities import entity_row
from podcast_scraper.db.schema import entities
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_data import Relationship
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_graph import Corpus
from tests.unit.podcast_scraper.db.test_db_knowledge import _load, _release, _show, _thing, SPEC

pytestmark = pytest.mark.unit

ADMIN = {"viewer": Viewer.ADMIN}
REPORTS = replace(SPEC, dataset_id="reports", title="Reports")


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


def _product(key: str, vendor: str, product: str) -> Any:
    props = {"vendor": vendor, "product": product}
    return _thing(key, f"{vendor} {product}", "product", props=props)


def _link(a: str, type_: str, b: str, **props: Any) -> Relationship:
    return Relationship(key=f"{a}|{type_}|{b}", type=type_, from_key=a, to_key=b, props=props)


def _needs(a: str, b: str, impact: str = "") -> Relationship:
    proof = [{"quote": f"{a} runs on {b}", "document": "d", "date": "2020-01-01", "url": ""}]
    return _link(a, "needs", b, proof=proof, impact=impact)


def _weak(key: str, day: str) -> Any:
    props = {"number": f"CVE-{key}", "listed_on": day}
    return _thing(key, f"Fault {key}", "security.weakness", props=props)


@pytest.fixture
def world(conn: Connection) -> Connection:
    """Orion by Sun is struck by a campaign and a weakness, and Ruby by Moon by a later weakness."""
    attacks = _release(
        [
            _product("orion", "Sun", "Orion"),
            _product("ruby", "Moon", "Ruby"),
            _weak("w1", "2021-01-01"),
            _weak("w2", "2022-01-01"),
            _thing("camp", "Big One", "security.campaign"),
            _thing("gang", "Gang", "security.group"),
            _thing("t1", "Phish", "security.technique"),
            _thing("mal", "Worm", "security.malware"),
            _thing("m1", "Train people", "security.mitigation"),
        ],
        [
            _link("w1", "security.weakness_in", "orion"),
            _link("w2", "security.weakness_in", "ruby"),
            _link("camp", "security.went_through", "orion", known_on="2020-12"),
            _link("camp", "security.uses", "t1"),
            _link("camp", "security.uses", "mal"),
            _link("camp", "security.attributed_to", "gang"),
            _link("m1", "security.mitigates", "t1"),
        ],
    )
    reports = _release(
        [
            _product("orion", "Sun", "Orion"),
            _thing("sun", "Sun", "company"),
            _thing("sunlight", "Sun security devices", "product"),
            _thing("monitoring", "Monitoring", "product"),
            *(_thing(k, k.title(), "product") for k in ("ann", "bob", "cat", "dan", "eve")),
            _thing("water", "Water", "product"),
        ],
        [
            _needs("ann", "orion", impact="we would stop"),
            _needs("bob", "sun"),
            _needs("cat", "sunlight"),
            _needs("dan", "monitoring"),
            _needs("eve", "water"),
            _link("sun", "makes", "orion"),
            _link("orion", "kind_of", "monitoring"),
        ],
    )
    _load(conn, attacks)
    _show(conn)
    _load(conn, reports, spec=REPORTS)
    _show(conn, spec=REPORTS)
    return conn


def _risk(conn: Connection, id_: str = "camp") -> dict[str, str]:
    got = exposure.attack(conn, f"object:test:{id_}", **ADMIN)
    return {r["who"]: r["level"] for r in got["at_risk"]}


def test_who_depends_on_what_an_event_bears_on_and_how_closely(world: Connection) -> None:
    """Only by stored relationships: Ann on the product, Bob on who provides it, Dan on the kind
    it is of. Cat depends on another product with a like name, and no name is matched."""
    assert _risk(world) == {"Ann": "dependent", "Bob": "provider", "Dan": "kind"}
    assert _risk(world, "w2") == {}


def test_an_event_says_what_it_bears_on_who_is_behind_it_and_what_counters_it(
    world: Connection,
) -> None:
    got = exposure.attack(world, "object:test:camp", **ADMIN)
    assert [s["label"] for s in got["struck"]] == ["Sun Orion"] and got["known_on"] == "2020-12"
    assert got["by"] == ["Gang"] and got["used"] == [
        {"label": "Malware", "names": ["Worm"]},
        {"label": "Techniques", "names": ["Phish"]},
    ]
    assert [(m["label"], m["against"], m["id"]) for m in got["measures"]] == [
        ("Train people", 1, "object:test:m1")
    ]
    assert got["ways"] == 2 and got["core"] == "event" and got["same"] == []
    first = got["at_risk"][0]
    assert set(first) == {"who", "who_id", "named", "level", "struck", "words", "impact", "path"}
    assert first["who_id"] == "object:test:ann" and first["named"] == "Sun Orion"
    assert first["impact"] == "we would stop" and first["words"][0]["quote"] == "ann runs on orion"


CATALOGUE = [{"dataset": "Catalogue", "version": "v1", "released_at": "2026-01-01"}]
STATED = [{"dataset": "Reports", "version": "v1", "released_at": "2026-01-01"}]


def _path(conn: Connection, who: str) -> list[tuple[str, str, str, list[Any]]]:
    got = exposure.attack(conn, "object:test:camp", **ADMIN)
    (row,) = [r for r in got["at_risk"] if r["who"] == who]
    return [(p["from"], p["relationship"], p["to"], p["sources"]) for p in row["path"]]


def test_every_answer_carries_its_path_and_who_states_each_step(world: Connection) -> None:
    """From the one who depends to the event, step by step, each with its dataset and release."""
    hit = ("Big One", "went through", "Sun Orion", CATALOGUE)
    assert _path(world, "Ann") == [("Ann", "uses or needs", "Sun Orion", STATED), hit]
    assert _path(world, "Bob") == [
        ("Bob", "uses or needs", "Sun", STATED),
        ("Sun", "makes", "Sun Orion", STATED),
        hit,
    ]
    assert _path(world, "Dan") == [
        ("Dan", "uses or needs", "Monitoring", STATED),
        ("Sun Orion", "is a kind of", "Monitoring", STATED),
        hit,
    ]
    got = exposure.attack(world, "object:test:camp", **ADMIN)
    assert got["struck"] == [
        {
            "id": "object:test:orion",
            "label": "Sun Orion",
            "entity_type": "product",
            "relationship": "went through",
            "sources": CATALOGUE,
            "proof": [],
            # Who makes it is stated by the other dataset, and says so.
            "provided_by": [{"id": "object:test:sun", "label": "Sun", "sources": STATED}],
        }
    ]
    assert got["behind"] == [
        {
            "id": "object:test:gang",
            "label": "Gang",
            "entity_type": "security.group",
            "sources": CATALOGUE,
        }
    ]
    assert got["measures"][0]["sources"] == CATALOGUE
    # A weakness is a condition that the product has, not an event that happened to it.
    weak = exposure.attack(world, "object:test:w1", **ADMIN)
    assert weak["core"] == "condition" and weak["struck"][0]["relationship"] == "is a weakness in"


def test_an_events_page_says_what_else_is_stated_of_it_in_the_types_own_words(
    world: Connection,
) -> None:
    """The page's parts read relationships by the core relationship they extend. A module's type
    that extends none, such as "exploits", is not lost: it is told in the type's own words, with
    what its source says of the relationship, and no page names the type."""
    matrix = replace(SPEC, dataset_id="matrix", title="Matrix")
    reports = ["https://a.test/one", "https://b.test/two"]
    said = _release(
        [
            _weak("w1", "2021-01-01"),
            _thing("gang", "Gang", "security.group"),
            _thing("crew", "Crew", "security.group"),
            _thing("m1", "Train people", "security.mitigation"),
        ],
        [
            _link("gang", "security.exploits", "w1", products=["Orion"], references=reports),
            _link("crew", "security.exploits", "w1"),
            _link("m1", "security.mitigates", "w1"),
        ],
    )
    # Before anybody states more, a weakness has nothing else, and neither has the campaign:
    # what it went through, used and is attributed to is told by the page's other parts.
    assert exposure.attack(world, "object:test:w1", **ADMIN)["stated"] == []
    assert exposure.attack(world, "object:test:camp", **ADMIN)["stated"] == []
    _load(world, said, spec=matrix)
    assert exposure.attack(world, "object:test:w1", **ADMIN)["stated"] == []
    _show(world, spec=matrix)
    got = exposure.attack(world, "object:test:w1", **ADMIN)["stated"]
    assert [(g["type"], g["way"], g["label"], g["count"]) for g in got] == [
        ("security.exploits", "in", "is exploited by", 2),
        ("security.mitigates", "in", "is countered by", 1),
    ]
    crew, gang = got[0]["entities"]
    assert (crew["label"], crew["props"]) == ("Crew", {})
    assert gang == {
        "id": "object:test:gang",
        "label": "Gang",
        "entity_type": "security.group",
        "props": {"products": ["Orion"], "references": reports},
        "sources": [{"dataset": "Matrix", "version": "v1", "released_at": "2026-01-01"}],
    }
    # A relationship that reads the same both ways is one part, whichever way it is stated.
    both = _release(
        [_weak("w1", "2021-01-01"), _thing("gang", "Gang", "security.group")],
        [
            _link("gang", "security.related_to", "w1", word="delivers"),
            _link("w1", "security.related_to", "gang"),
        ],
    )
    other = replace(SPEC, dataset_id="other", title="Other")
    _load(world, both, spec=other)
    _show(world, spec=other)
    related = [
        g
        for g in exposure.attack(world, "object:test:w1", **ADMIN)["stated"]
        if g["type"] == "security.related_to"
    ]
    assert [(g["way"], g["label"], g["count"]) for g in related] == [("both", "is related to", 1)]
    assert related[0]["entities"][0]["props"] == {"word": "delivers"}
    _show(world, "no", spec=other)
    # A dataset that is no longer shown says nothing here either.
    _show(world, "no", spec=matrix)
    assert exposure.attack(world, "object:test:w1", **ADMIN)["stated"] == []


def test_an_event_names_the_documents_that_are_about_it(world: Connection) -> None:
    library = replace(SPEC, dataset_id="library", title="Library")
    reports = [
        _thing(f"r{n}", f"Report {n}", "security.analysis", props={"published": f"2021-01-{n:02d}"})
        for n in range(1, 13)
    ]
    covers = [_link(r.key, "security.covers", "camp") for r in reports]
    camp = _thing("camp", "Big One", "security.campaign")
    _load(world, _release([camp, *reports], covers), spec=library)
    assert exposure.attack(world, "object:test:camp", **ADMIN)["documented"]["count"] == 0
    _show(world, spec=library)
    found = exposure.attack(world, "object:test:camp", **ADMIN)["documented"]
    assert found["count"] == 12 and len(found["documents"]) == exposure.max_documented()
    newest = found["documents"][0]
    assert (newest["label"], newest["published"]) == ("Report 12", "2021-01-12")
    assert newest["sources"] == [
        {"dataset": "Library", "version": "v1", "released_at": "2026-01-01"}
    ]


def test_what_two_catalogues_state_of_one_entity_counts_once(world: Connection) -> None:
    """Fay depends on Orion as another catalogue names it. Until the two are known to be one,
    that reaches nobody; then Fay is found, and nothing is counted twice."""
    other = replace(SPEC, dataset_id="other", title="Other")
    theirs = _thing("orion-x", "Orion Platform", "product")
    _load(
        world,
        _release([theirs, _thing("fay", "Fay", "product")], [_needs("fay", "orion-x")]),
        spec=other,
    )
    _show(world, spec=other)
    assert "Fay" not in _risk(world)
    same.decide(world, "object:test:orion", "object:test:orion-x", kind=same.SAME, reviewer="ann")
    same.rebuild(world, ["test/catalogue", "test/reports", "test/other"])
    assert _risk(world) == {
        "Ann": "dependent",
        "Bob": "provider",
        "Dan": "kind",
        "Fay": "dependent",
    }
    listed = {a["label"]: a for a in exposure.attacks(world, **ADMIN)["attacks"]}
    assert (listed["Big One"]["at_risk"], listed["Big One"]["maybe"]) == (2, 2)
    assert listed["Big One"]["struck"] == ["Sun Orion"]
    # Asked by the other catalogue's id for a joined event, it answers as the one that is shown.
    twin = _thing("camp-x", "The Big One", "security.campaign")
    _load(
        world,
        _release(
            [theirs, _thing("fay", "Fay", "product"), twin], [_needs("fay", "orion-x")], day=2
        ),
        raw="more",
        spec=other,
    )
    same.decide(world, "object:test:camp", "object:test:camp-x", kind=same.SAME, reviewer="ann")
    same.rebuild(world, ["test/catalogue", "test/reports", "test/other"])
    got = exposure.attack(world, "object:test:camp-x", **ADMIN)
    assert got["id"] == "object:test:camp" and [s["id"] for s in got["same"]] == [
        "object:test:camp-x"
    ]
    assert [s["dataset"] for s in got["sources"]] == ["Catalogue", "Other"]


def test_the_list_is_the_latest_first_and_counts_each_level(world: Connection) -> None:
    got = exposure.attacks(world, **ADMIN)
    assert [a["label"] for a in got["attacks"]] == ["Fault w1", "Big One"]
    assert [(a["at_risk"], a["maybe"]) for a in got["attacks"]] == [(1, 2), (1, 2)]
    assert "unclear" not in got["attacks"][0]
    every = exposure.attacks(world, touching=False, **ADMIN)
    assert [a["label"] for a in every["attacks"]] == ["Fault w2", "Fault w1", "Big One"]
    assert exposure.attacks(world, q="cve-w1", **ADMIN)["total"] == 1


def test_a_dependence_without_evidence_is_not_read(world: Connection) -> None:
    bare = _link("eve", "needs", "orion")
    held = _release(
        [_product("orion", "Sun", "Orion"), _thing("eve", "Eve", "product")], [bare], day=2
    )
    _load(world, held, spec=replace(SPEC, dataset_id="bare"))
    _show(world, spec=replace(SPEC, dataset_id="bare"))
    assert "Eve" not in _risk(world)


def test_an_event_that_is_over_is_listed_only_when_asked_for(world: Connection) -> None:
    past = _thing("w3", "Fault w3", "security.weakness", props={"matters_until": "2020-01-01"})
    orion = _product("orion", "Sun", "Orion")
    more = replace(SPEC, dataset_id="more")
    _load(world, _release([past, orion], [_link("w3", "security.weakness_in", "orion")]), spec=more)
    _show(world, spec=more)
    assert "Fault w3" not in {a["label"] for a in exposure.attacks(world, **ADMIN)["attacks"]}
    every = exposure.attacks(world, over=True, **ADMIN)["attacks"]
    assert "Fault w3" in {a["label"] for a in every}


def test_a_dataset_that_is_not_shown_says_nothing(world: Connection) -> None:
    _show(world, "no", spec=REPORTS)
    assert _risk(world) == {}
    _show(world, "no")
    with pytest.raises(exposure.NoSuchAttack):
        exposure.attack(world, "object:test:camp", **ADMIN)
    assert exposure.attacks(world, touching=False, **ADMIN)["total"] == 0


def test_only_an_attack_is_one(world: Connection) -> None:
    for id_ in ("object:test:orion", "object:test:none"):
        with pytest.raises(exposure.NoSuchAttack):
            exposure.attack(world, id_, **ADMIN)


def test_what_a_dataset_is_worth_in_numbers(world: Connection) -> None:
    got = knowledge_assess.assess(world, SPEC.provider, SPEC.dataset_id)
    assert got["entities"]["security.weakness"] == 2
    assert got["relationships"]["security.weakness_in"] == 2
    assert got["whole"]["without_any_link"] == {"count": 0, "such_as": []}
    assert got["shared"]["same_thing"] == 1
    events = got["events"]
    assert (events["count"], events["named_by_somebody"]) == (3, 2)
    reports = knowledge_assess.assess(world, REPORTS.provider, REPORTS.dataset_id)
    assert reports["events"] == {"count": 0} and reports["shown"] == "yes"
    with pytest.raises(knowledge_assess.NotLoaded):
        knowledge_assess.assess(world, "no", "such")


def test_an_event_of_which_nothing_is_said_to_be_affected_is_still_listed(
    world: Connection,
) -> None:
    """No catalogue says what most campaigns went through: they have who is behind them."""
    more = replace(SPEC, dataset_id="more")
    quiet = _thing("quiet", "Quiet One", "security.campaign", props={"last_seen": "2023-05-01"})
    gang = _thing("gang", "Gang", "security.group")
    said = [_link("quiet", "security.attributed_to", "gang")]
    _load(world, _release([quiet, gang], said), spec=more)
    _show(world, spec=more)
    assert "Quiet One" not in {a["label"] for a in exposure.attacks(world, **ADMIN)["attacks"]}
    listed = exposure.attacks(world, touching=False, **ADMIN)["attacks"]
    assert [(a["label"], a["known_on"], a["struck"]) for a in listed][0] == (
        "Quiet One",
        "2023-05-01",
        [],
    )
    got = exposure.attack(world, "object:test:quiet", **ADMIN)
    assert got["struck"] == [] and got["at_risk"] == []
    # The day says what it is a day of: this one is when the campaign was last seen.
    assert (got["known_on"], got["known_as"]) == ("2023-05-01", "last seen")
    weak = exposure.attack(world, "object:test:w1", **ADMIN)
    assert (weak["known_on"], weak["known_as"]) == ("2021-01-01", "listed on")
    camp = exposure.attack(world, "object:test:camp", **ADMIN)
    assert (camp["known_on"], camp["known_as"]) == ("2020-12", "known since")
    assert [b["label"] for b in got["behind"]] == ["Gang"]


def test_an_event_names_the_served_items_whose_text_names_what_is_on_its_page(
    world: Connection,
) -> None:
    """By the name alone, and only where the type fits: the group, the product, the event."""
    corpus = Corpus(world)
    for natural_id, label in (
        ("org:gang", "GANG"),
        ("object:sun-orion", "Sun Orion"),
        # A topic is no entity, and an organisation is no campaign: neither is taken for one.
        ("topic:gang", "Gang"),
        ("org:big-one", "Big One"),
    ):
        made = insert(entities).values(**entity_row(natural_id, label))
        corpus.e[natural_id] = world.execute(made.returning(entities.c.entity_id)).scalar_one()
    new, _ = corpus.item("m-new", datetime(2024, 5, 2, tzinfo=timezone.utc))
    old, _ = corpus.item("m-old", datetime(2023, 1, 1, tzinfo=timezone.utc))
    hidden, _ = corpus.item("m-hidden", datetime(2025, 1, 1, tzinfo=timezone.utc), served=0)
    for item, natural_id in (
        (new, "org:gang"),
        (new, "object:sun-orion"),
        (old, "object:sun-orion"),
        (old, "org:big-one"),
        (old, "topic:gang"),
        (hidden, "org:gang"),
    ):
        corpus.mention(item, natural_id)
    got = exposure.attack(world, "object:test:camp", **ADMIN)["mentioned"]
    assert (got["count"], got["more"]) == (2, False)
    assert got["items"] == [
        {
            "slug": "slug-m-new",
            "title": "Episode m-new",
            "content_type": "podcast_episode",
            "published": "2024-05-02",
            "names": ["Gang", "Sun Orion"],
        },
        {
            "slug": "slug-m-old",
            "title": "Episode m-old",
            "content_type": "podcast_episode",
            "published": "2023-01-01",
            "names": ["Sun Orion"],
        },
    ]
    # Ruby is on the other weakness's page, and nothing names it.
    assert exposure.attack(world, "object:test:w2", **ADMIN)["mentioned"]["count"] == 0


def test_what_one_dataset_adds_to_a_relationship_another_states_is_kept(conn: Connection) -> None:
    """Two datasets state that Ann needs Orion, the first without words and the second with a
    quote; and two that the campaign went through it, only the second with the day. The evidence
    and the day are read whichever dataset was loaded first."""
    first = replace(SPEC, dataset_id="first", title="First")
    second = replace(SPEC, dataset_id="second", title="Second")
    things = [
        _product("orion", "Sun", "Orion"),
        _thing("ann", "Ann", "product"),
        _thing("camp", "Big One", "security.campaign"),
    ]
    bare = [_link("ann", "needs", "orion"), _link("camp", "security.went_through", "orion")]
    _load(conn, _release(things, bare), spec=first)
    full = [
        _needs("ann", "orion", impact="we would stop"),
        _link("camp", "security.went_through", "orion", known_on="2020-12"),
    ]
    _load(conn, _release(things, full), spec=second)
    _show(conn, spec=first)
    _show(conn, spec=second)
    got = exposure.attack(conn, "object:test:camp", **ADMIN)
    (ann,) = got["at_risk"]
    assert (ann["who"], ann["level"], ann["impact"]) == ("Ann", "dependent", "we would stop")
    assert ann["words"][0]["quote"] == "ann runs on orion"
    assert [s["dataset"] for s in ann["path"][0]["sources"]] == ["First", "Second"]
    assert [s["dataset"] for s in got["struck"][0]["sources"]] == ["First", "Second"]
    assert (got["known_on"], got["known_as"]) == ("2020-12", "known since")
    assert exposure.attacks(conn, **ADMIN)["attacks"][0]["at_risk"] == 1


def test_an_event_is_read_as_its_catalogues_stood_on_a_day(conn: Connection) -> None:
    """The first release says that the campaign was by Gang and went through Orion. The second,
    four days later, renames it, gives it to Crew and no longer says what it went through. Asked
    as of a day between the two, the first is the answer, with the release that said it."""
    orion, gang = _product("orion", "Sun", "Orion"), _thing("gang", "Gang", "security.group")
    crew = _thing("crew", "Crew", "security.group")
    first = [
        _link("camp", "security.attributed_to", "gang"),
        _link("camp", "security.went_through", "orion", known_on="2020-12"),
    ]
    old = _thing("camp", "Big One", "security.campaign")
    _load(conn, _release([orion, gang, crew, old], first, day=1))
    new = _thing("camp", "The Big One", "security.campaign", props={"last_seen": "2025-06-01"})
    second = [_link("camp", "security.attributed_to", "crew")]
    _load(conn, _release([orion, gang, crew, new], second, day=5), raw="later", allow_loss=True)
    _show(conn)
    camp = "object:test:camp"

    def on(day: Any) -> tuple[str, list[str], list[str], Any]:
        got = exposure.attack(conn, camp, as_of=day, **ADMIN)
        version = [s["version"] for s in got["sources"]]
        return got["label"], got["by"], [s["label"] for s in got["struck"]], (version, got["as_of"])

    assert on(None) == ("The Big One", ["Crew"], [], (["v5"], None))
    assert on(date(2026, 1, 3)) == ("Big One", ["Gang"], ["Sun Orion"], (["v1"], "2026-01-03"))
    assert on(date(2026, 1, 5))[:2] == ("The Big One", ["Crew"])
    then = exposure.attack(conn, camp, as_of=date(2026, 1, 3), **ADMIN)
    assert then["behind"][0]["sources"] == [
        {"dataset": "Catalogue", "version": "v1", "released_at": "2026-01-01"}
    ]
    assert (then["known_on"], then["known_as"]) == ("2020-12", "known since")
    # Before its first release the catalogue said nothing.
    with pytest.raises(exposure.NoSuchAttack):
        exposure.attack(conn, camp, as_of=date(2025, 12, 31), **ADMIN)
    listed = exposure.attacks(conn, touching=False, as_of=date(2026, 1, 3), **ADMIN)["attacks"]
    assert [(a["label"], a["struck"]) for a in listed] == [("Big One", ["Sun Orion"])]
    assert exposure.attacks(conn, touching=False, as_of=date(2025, 12, 31), **ADMIN)["total"] == 0
    assert [a["label"] for a in exposure.attacks(conn, touching=False, **ADMIN)["attacks"]] == [
        "The Big One"
    ]


def test_as_of_a_day_only_items_published_by_then_name_what_is_on_the_page(
    world: Connection,
) -> None:
    corpus = Corpus(world)
    made = insert(entities).values(**entity_row("org:gang", "Gang"))
    corpus.e["org:gang"] = world.execute(made.returning(entities.c.entity_id)).scalar_one()
    early, _ = corpus.item("as-early", datetime(2026, 1, 2, tzinfo=timezone.utc))
    late, _ = corpus.item("as-late", datetime(2026, 3, 1, tzinfo=timezone.utc))
    corpus.mention(early, "org:gang")
    corpus.mention(late, "org:gang")
    camp = "object:test:camp"
    assert exposure.attack(world, camp, **ADMIN)["mentioned"]["count"] == 2
    then = exposure.attack(world, camp, as_of=date(2026, 2, 1), **ADMIN)["mentioned"]
    assert [m["title"] for m in then["items"]] == ["Episode as-early"]


def test_a_past_day_is_read_through_the_record_that_existed_then(conn: Connection) -> None:
    """Two catalogues' records of one campaign are joined today, and the one shown first is of a
    release later than the day asked for. The event is still there on that day: read through the
    record that existed then, as that catalogue stated it."""
    first = replace(SPEC, dataset_id="first", title="First")
    second = replace(SPEC, dataset_id="second", title="Second")
    orion, gang = _product("orion", "Sun", "Orion"), _thing("gang", "Gang", "security.group")
    early = _thing("camp-b", "Big One", "security.campaign")
    stated = [
        _link("camp-b", "security.attributed_to", "gang"),
        _link("camp-b", "security.went_through", "orion", known_on="2020-12"),
    ]
    _load(conn, _release([orion, gang, early], stated, day=1), spec=second)
    late = _thing("camp-a", "The Big One", "security.campaign")
    _load(conn, _release([late], day=20), spec=first)
    _show(conn, spec=first)
    _show(conn, spec=second)
    a, b = "object:test:camp-a", "object:test:camp-b"
    before = exposure.attack(conn, b, as_of=date(2026, 1, 10), **ADMIN)
    same.decide(conn, a, b, kind=same.SAME, reviewer="ann")
    same.rebuild(conn, ["test/first", "test/second"])
    now = exposure.attack(conn, b, **ADMIN)
    assert (now["id"], now["label"], now["by"]) == (a, "The Big One", ["Gang"])
    then = exposure.attack(conn, b, as_of=date(2026, 1, 10), **ADMIN)
    assert (then["id"], then["label"], then["by"]) == (b, "Big One", ["Gang"])
    assert [s["label"] for s in then["struck"]] == ["Sun Orion"] and then["same"] == []
    assert [s["dataset"] for s in then["sources"]] == ["Second"]
    assert (then["label"], then["by"]) == (before["label"], before["by"])
    # Asked by the record that did not exist yet, it is the same event of that day.
    assert exposure.attack(conn, a, as_of=date(2026, 1, 10), **ADMIN)["id"] == b
    listed = exposure.attacks(conn, touching=False, as_of=date(2026, 1, 10), **ADMIN)["attacks"]
    assert [(e["id"], e["label"], e["struck"]) for e in listed] == [(b, "Big One", ["Sun Orion"])]
    # On a day when both existed, it is one event with both catalogues behind it.
    both = exposure.attack(conn, b, as_of=date(2026, 1, 25), **ADMIN)
    assert (both["id"], [s["dataset"] for s in both["sources"]]) == (a, ["First", "Second"])
    assert [s["id"] for s in both["same"]] == [b]


def test_as_of_a_day_the_items_of_that_day_are_found_however_many_came_later(
    world: Connection,
) -> None:
    corpus = Corpus(world)
    made = insert(entities).values(**entity_row("org:gang", "Gang"))
    corpus.e["org:gang"] = world.execute(made.returning(entities.c.entity_id)).scalar_one()
    early, _ = corpus.item("of-old", datetime(2026, 1, 2, tzinfo=timezone.utc))
    corpus.mention(early, "org:gang")
    for n in range(exposure.max_mentions() + 3):
        newer, _ = corpus.item(f"of-new-{n}", datetime(2026, 6, 1 + n, tzinfo=timezone.utc))
        corpus.mention(newer, "org:gang")
    camp = "object:test:camp"
    now = exposure.attack(world, camp, **ADMIN)["mentioned"]
    assert (len(now["items"]), now["more"]) == (exposure.max_mentions(), True)
    then = exposure.attack(world, camp, as_of=date(2026, 2, 1), **ADMIN)["mentioned"]
    assert ([m["title"] for m in then["items"]], then["more"]) == (["Episode of-old"], False)


def test_of_two_days_for_one_relationship_the_later_is_the_day_it_became_known() -> None:
    props: dict[str, Any] = {"known_on": "2026-01-01", "impact": "a", "proof": [{"quote": "x"}]}
    exposure._add(props, {"known_on": "2026-05-01", "impact": "b", "proof": [{"quote": "y"}]})
    # The words of both, the first one's account of what it would do, and the later day.
    assert props == {
        "known_on": "2026-05-01",
        "impact": "a",
        "proof": [{"quote": "x"}, {"quote": "y"}],
    }


def test_a_day_that_has_not_come_is_refused(world: Connection) -> None:
    for day in (date(9999, 12, 31), datetime.now(timezone.utc).date().replace(year=2999)):
        with pytest.raises(exposure.BadDay, match="has not come"):
            exposure.attack(world, "object:test:camp", as_of=day, **ADMIN)
        with pytest.raises(exposure.BadDay):
            exposure.attacks(world, as_of=day, **ADMIN)
