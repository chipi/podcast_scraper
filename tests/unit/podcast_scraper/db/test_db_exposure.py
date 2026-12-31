"""From an event to who is stated to depend on what it bears on, on the test database. Every test
rolls its transaction back."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection

from podcast_scraper.db import exposure, knowledge_assess
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_data import Relationship
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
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
    assert _risk(world) == {"Ann": "product", "Bob": "maker", "Dan": "kind"}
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
    assert got["measures"] == [{"label": "Train people", "against": 1}]
    first = got["at_risk"][0]
    assert set(first) == {"who", "who_id", "named", "level", "struck", "words", "impact"}
    assert first["who_id"] == "object:test:ann" and first["named"] == "Sun Orion"
    assert first["impact"] == "we would stop" and first["words"][0]["quote"] == "ann runs on orion"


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
