"""The competency questions of the world-events vocabulary (disasters, shortages, trade rules),
each answered on a small fixture from what its sources state. A change that breaks an answer fails
here, and the answer is the same on the event's page, in the search and in the graph. Every test
rolls its transaction back."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection

from podcast_scraper import knowledge_describe, ontology
from podcast_scraper.db import exposure, knowledge
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_data import Relationship
from podcast_scraper.knowledge_types import competency_questions, registry
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_knowledge import _load, _release, _show, _thing, SPEC

pytestmark = pytest.mark.unit

ADMIN = {"viewer": Viewer.ADMIN}
DISASTERS = replace(SPEC, dataset_id="disasters", title="Disasters")
SHORTAGES = replace(SPEC, dataset_id="shortages", title="Shortages")
RULES = replace(SPEC, dataset_id="rules", title="Trade rules")
QUAKE, SHORT, RULE = (f"object:test:{k}" for k in ("quake", "short", "rule"))
JAPAN, WATER, MAKER = (f"object:test:{k}" for k in ("jp", "water", "acme"))


def _link(a: str, type_: str, b: str, **props: Any) -> Relationship:
    return Relationship(key=f"{a}|{type_}|{b}", type=type_, from_key=a, to_key=b, props=props)


def _said(source: Any) -> list[tuple[str, str]]:
    return [(s["dataset"], s["version"]) for s in source["sources"]]


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


@pytest.fixture
def world(conn: Connection) -> Connection:
    """An earthquake that struck Japan; a shortage of sterile water, which Acme makes; and a
    trade rule for chips and for Iran."""
    japan, iran = _thing("jp", "Japan", "country"), _thing("ir", "Iran", "country")
    quake = _thing("quake", "M 7.1 earthquake, east of Hokkaido", "event.disaster")
    struck = [_link("quake", "event.hit", "jp", known_on="2026-03-04")]
    _load(conn, _release([japan, quake], struck), spec=DISASTERS)
    water = _thing("water", "Sterile water", "product")
    short = _thing("short", "Shortage of sterile water", "event.shortage")
    acme = _thing("acme", "Acme Pharma", "company")
    stated = [
        _link("short", "event.short_of", "water", known_on="2026-01-10"),
        _link("acme", "makes", "water"),
    ]
    _load(conn, _release([water, short, acme], stated), spec=SHORTAGES)
    chips = _thing("chips", "Advanced chips", "product")
    rule = _thing("rule", "Rule on advanced chips (2026-02-01)", "event.rule")
    limits = [
        _link("rule", "event.limits", "chips", known_on="2026-02-01"),
        _link("rule", "event.limits", "ir", known_on="2026-02-01"),
    ]
    _load(conn, _release([iran, chips, rule], limits), spec=RULES)
    for spec in (DISASTERS, SHORTAGES, RULES):
        _show(conn, spec=spec)
    return conn


def _neighbours(conn: Connection, natural_id: str) -> set[tuple[str, str, str]]:
    found = knowledge.neighbourhood(conn, natural_id)
    assert found is not None
    return {(e["type"], e["from"], e["to"]) for e in found["edges"]}


def test_1_which_countries_a_disaster_struck(world: Connection) -> None:
    got = exposure.attack(world, QUAKE, **ADMIN)
    assert (got["core"], got["known_on"], got["known_as"]) == ("event", "2026-03-04", "known since")
    (on,) = got["struck"]
    assert (on["id"], on["label"], on["relationship"]) == (JAPAN, "Japan", "struck")
    assert _said(on) == [("Disasters", "v1")]
    # Nobody is said to depend on a country here: nobody is derived.
    assert got["at_risk"] == []
    assert ("event.hit", QUAKE, JAPAN) in _neighbours(world, QUAKE)
    assert [t["id"] for t in knowledge.find(world, "hokkaido")] == [QUAKE]
    listed = exposure.attacks(world, touching=False, q="hokkaido", **ADMIN)["attacks"]
    assert [(a["id"], a["struck"]) for a in listed] == [(QUAKE, ["Japan"])]


def test_2_what_is_short_and_who_makes_it(world: Connection) -> None:
    got = exposure.attack(world, SHORT, **ADMIN)
    # A shortage is a condition that the product has, not an event that happened to it.
    assert (got["core"], got["known_on"]) == ("condition", "2026-01-10")
    (on,) = got["struck"]
    assert (on["id"], on["label"], on["relationship"]) == (
        WATER,
        "Sterile water",
        "is a shortage of",
    )
    (maker,) = on["provided_by"]
    assert (maker["id"], maker["label"]) == (MAKER, "Acme Pharma")
    assert _said(maker) == [("Shortages", "v1")] == _said(on)
    assert ("makes", MAKER, WATER) in _neighbours(world, WATER)
    assert ("event.short_of", SHORT, WATER) in _neighbours(world, SHORT)
    # Found by its name, first; the product whose name stands in it comes after.
    assert [t["id"] for t in knowledge.find(world, "shortage of sterile water")] == [SHORT, WATER]


def test_3_what_a_trade_rule_sets_rules_for(world: Connection) -> None:
    got = exposure.attack(world, RULE, **ADMIN)
    assert got["core"] == "event"
    assert sorted((s["label"], s["relationship"], s["entity_type"]) for s in got["struck"]) == [
        ("Advanced chips", "sets rules for", "product"),
        ("Iran", "sets rules for", "country"),
    ]
    assert all(_said(s) == [("Trade rules", "v1")] for s in got["struck"])
    assert {t for t, a, _b in _neighbours(world, RULE) if a == RULE} == {"event.limits"}
    assert knowledge.find(world, "rule on advanced chips")[0]["id"] == RULE


def test_every_question_is_proven_here_or_says_what_is_missing() -> None:
    questions = competency_questions()["event"]
    # As the shipped module of the ontology asks them: nothing here is declared in code.
    module = next(m for m in ontology.shipped() if m.name == "event")
    assert questions == module.questions and len(questions) == 5
    assert [q.number for q in questions] == list(range(1, len(questions) + 1))
    for q in questions:
        if q.closed:
            assert callable(globals().get(q.test)), f"question {q.number} names no test here"
            assert not q.gap
        else:
            assert q.gap and not q.test, f"question {q.number} is open and says nothing of why"
    proven = {name for name in globals() if name.startswith("test_") and name[5:6].isdigit()}
    assert proven == {q.test for q in questions if q.closed}


PAGES = Path(__file__).resolve().parents[4] / "docs" / "architecture" / "corpus" / "verticals"


def test_the_vocabularys_page_says_what_the_code_declares() -> None:
    """The page is generated. When a type, a source or a question changes, write it again:
    ``podcast_scraper knowledge describe event --inventory <the kept file>``."""
    kept = json.loads((PAGES / "event.inventory.json").read_text(encoding="utf-8"))
    page = (PAGES / "event.md").read_text(encoding="utf-8")
    assert knowledge_describe.describe("event", kept) == page
    declared = {n for n in registry().entity_types if n.startswith("event.")}
    assert set(kept["entities"]) == declared
