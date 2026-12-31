"""From an attack to who is at risk by it, on the test database (corpus_0050, RFC-151). Every test
rolls its transaction back."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from podcast_scraper.db import exposure, knowledge_assess
from podcast_scraper.db.schema import name_decisions
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_data import Link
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


def _link(a: str, type_: str, b: str, **props: Any) -> Link:
    return Link(key=f"{a}|{type_}|{b}", type=type_, from_key=a, to_key=b, props=props)


def _needs(a: str, b: str, impact: str = "") -> Link:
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
            _thing("sun", "Sun", "product"),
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


def _risk(conn: Connection, id_: str = "camp") -> dict[str, tuple[str, bool]]:
    got = exposure.attack(conn, f"object:test:{id_}", **ADMIN)
    return {r["who"]: (r["level"], r["sure"]) for r in got["at_risk"]}


def test_who_is_at_risk_and_how_sure_it_is(world: Connection) -> None:
    assert _risk(world) == {
        "Ann": ("product", True),
        "Bob": ("maker", True),
        "Dan": ("kind", True),
        "Cat": ("maker", False),
    }
    assert _risk(world, "w2") == {}


def test_a_decision_on_a_name_is_about_the_things_written_id(world: Connection) -> None:
    """Not about its row: an undo and a load give the thing another row, and the word must hold."""
    got = exposure.attack(world, "object:test:camp", **ADMIN)
    assert {r["who"]: r["target"] for r in got["at_risk"]} == {
        "Ann": "thing:object:test:orion",
        "Bob": "maker:sun",
        "Dan": "thing:object:test:orion",
        "Cat": "maker:sun",
    }


def test_an_attack_says_what_it_struck_how_and_what_helps(world: Connection) -> None:
    got = exposure.attack(world, "object:test:camp", **ADMIN)
    assert [s["label"] for s in got["struck"]] == ["Sun Orion"] and got["known_on"] == "2020-12"
    assert got["by"] == ["Gang"] and got["used"] == [
        {"kind": "Malware", "names": ["Worm"]},
        {"kind": "Techniques", "names": ["Phish"]},
    ]
    assert got["measures"] == [{"label": "Train people", "against": 1}]
    first = got["at_risk"][0]
    assert first["impact"] == "we would stop" and first["words"][0]["quote"] == "ann runs on orion"


def test_the_list_is_the_latest_first_and_counts_the_sure_apart(world: Connection) -> None:
    got = exposure.attacks(world, **ADMIN)
    assert [(a["label"], a["at_risk"], a["maybe"], a["unclear"]) for a in got["attacks"]] == [
        ("Fault w1", 1, 2, 1),
        ("Big One", 1, 2, 1),
    ]
    assert exposure.attacks(world, touching=False, **ADMIN)["attacks"][0]["label"] == "Fault w2"
    assert exposure.attacks(world, q="cve-w1", **ADMIN)["total"] == 1
    page = exposure.attacks(world, limit=1, offset=1, **ADMIN)
    assert page["total"] == 2 and [a["label"] for a in page["attacks"]] == ["Big One"]


def test_a_persons_word_settles_an_unclear_name_and_can_be_taken_back(world: Connection) -> None:
    name, maker = "Sun  Security devices", "maker:sun"
    exposure.decide_name(world, name, maker, "same", by="ann")
    assert _risk(world)["Cat"] == ("maker", True)
    exposure.decide_name(world, name, maker, "different", by="ann")
    assert "Cat" not in _risk(world)
    exposure.decide_name(world, name, maker, None, by="bob")
    assert _risk(world)["Cat"] == ("maker", False)
    rows = world.execute(select(name_decisions.c.kind, name_decisions.c.withdrawn_by)).all()
    assert sorted(tuple(r) for r in rows) == [("different", "bob"), ("same", "ann")]


def test_an_event_that_is_over_is_listed_only_when_asked_for(world: Connection) -> None:
    past = _thing("w3", "Fault w3", "security.weakness", props={"matters_until": "2020-01-01"})
    orion = _product("orion", "Sun", "Orion")
    more = replace(SPEC, dataset_id="more")
    _load(world, _release([past, orion], [_link("w3", "security.weakness_in", "orion")]), spec=more)
    _show(world, spec=more)
    assert "Fault w3" not in {a["label"] for a in exposure.attacks(world, **ADMIN)["attacks"]}
    every = exposure.attacks(world, over=True, **ADMIN)["attacks"]
    assert "Fault w3" in {a["label"] for a in every}


def test_what_a_decision_refuses(world: Connection) -> None:
    for name, target, kind in (("a", "maker:b", "x"), ("a", "b", "same"), (" ", "maker:b", "same")):
        with pytest.raises(ValueError):
            exposure.decide_name(world, name, target, kind, by="ann")
    row = {"name_key": "a", "target": "maker:b", "kind": "same", "reviewer": "x"}
    world.execute(name_decisions.insert().values(row))
    with pytest.raises(IntegrityError, match="name_decisions_standing_idx"):
        world.execute(name_decisions.insert().values(row))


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


@pytest.mark.parametrize(
    "named, product, level",
    [
        ("Microsoft", "Windows", ("maker", True)),
        ("Microsoft Corporation", "Windows", ("maker", True)),
        ("Microsoft products", "Windows", ("maker", False)),
        ("Microsoft Azure Cloud", "Azure API Management", ("maker", False)),
        ("Microsoft Azure Cloud", "Windows", None),
        ("Microsoft Windows", "Windows", ("product", True)),
        ("our Microsoft Windows servers", "Windows", ("product", False)),
        ("Microsofty", "Windows", None),
    ],
)
def test_what_a_name_in_a_text_leads_to(named: str, product: str, level: Any) -> None:
    index = exposure.Index()
    index.add(exposure.Need("Ann", None, named, None, ()))
    struck = exposure.Struck(
        1, "object:test:x", product, "microsoft", frozenset({f"microsoft {product}".lower()})
    )
    got = [(found, sure) for _need, found, sure, _target in index.at_risk(struck)]
    assert got == ([] if level is None else [level])


def test_a_country_is_not_the_company_named_after_it() -> None:
    index = exposure.Index()
    for name in ("Taiwan", "Taiwan Semiconductor"):
        index.add(exposure.Need(name, None, name, None, ()))
    land = exposure.Struck(1, "object:test:x", "Taiwan", "", frozenset({"taiwan"}), whole=True)
    assert [n.who for n, _l, _s, _t in index.at_risk(land)] == ["Taiwan"]


@pytest.mark.parametrize(
    "maker, named, sure",
    [
        ("palo alto networks", "Palo Alto", True),
        ("palo alto networks", "Palo Alto firewall devices", None),
        ("palo alto networks", "Palo Alto security systems", False),
        ("rocket software", "Rocket", None),
        ("rocket software", "Rocket Software, Inc.", True),
    ],
)
def test_a_maker_called_by_its_short_name(maker: str, named: str, sure: Any) -> None:
    index = exposure.Index()
    index.add(exposure.Need("Ann", None, named, None, ()))
    struck = exposure.Struck(1, "object:test:x", "PAN-OS", maker, frozenset({f"{maker} pan-os"}))
    got = [found for _need, _level, found, _target in index.at_risk(struck)]
    assert got == ([] if sure is None else [sure])


def test_a_name_that_is_the_makers_too_is_not_the_product() -> None:
    index = exposure.Index()
    index.add(exposure.Need("Ann", None, "Drupal", None, ()))
    struck = exposure.Struck(
        1, "object:test:x", "Drupal Drupal", "drupal", frozenset({"drupal drupal"})
    )
    assert [(level, sure) for _n, level, sure, _t in index.at_risk(struck)] == [("maker", True)]


def test_what_a_dataset_is_worth_in_numbers(world: Connection) -> None:
    got = knowledge_assess.assess(world, SPEC.provider, SPEC.dataset_id)
    assert got["things"]["security.weakness"] == 2 and got["links"]["security.weakness_in"] == 2
    assert got["whole"]["without_any_link"] == {"count": 0, "such_as": []}
    assert got["shared"]["same_thing"] == 1
    events = got["events"]
    assert (events["count"], events["named_by_somebody"]) == (3, 2)
    reports = knowledge_assess.assess(world, REPORTS.provider, REPORTS.dataset_id)
    assert reports["events"] == {"count": 0} and reports["shown"] == "yes"
    with pytest.raises(knowledge_assess.NotLoaded):
        knowledge_assess.assess(world, "no", "such")
