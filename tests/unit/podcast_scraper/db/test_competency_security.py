"""The competency questions of the cybersecurity vertical, each answered on a small fixture: what
its catalogues state, and nothing a model read. A change that breaks an answer fails here, and the
answer is the same on the event's page, in the search and in the graph. Every test rolls its
transaction back."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.engine import Connection

from podcast_scraper import knowledge_describe, knowledge_expect, ontology
from podcast_scraper.db import exposure, knowledge, knowledge_same as same
from podcast_scraper.db.corpus_entities import entity_row
from podcast_scraper.db.schema import entities
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.knowledge_data import Relationship
from podcast_scraper.knowledge_types import competency_questions, registry
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_graph import Corpus
from tests.unit.podcast_scraper.db.test_db_knowledge import _load, _release, _show, _thing, SPEC

pytestmark = pytest.mark.unit

ADMIN = {"viewer": Viewer.ADMIN}
LISTED = replace(SPEC, dataset_id="listed", title="Exploited vulnerabilities")
ATTACK = replace(SPEC, dataset_id="attack", title="Attack catalogue")
ACTORS = replace(SPEC, dataset_id="actors", title="Actor catalogue")
LIBRARY = replace(SPEC, dataset_id="library", title="Report library")
ORDER = ["test/attack", "test/actors", "test/listed", "test/library"]

VULN, PRODUCT, CAMPAIGN, GROUP = (f"object:test:{k}" for k in ("cve-1", "gate", "storm", "bears"))


def _said(source: Any) -> list[tuple[str, str]]:
    return [(s["dataset"], s["version"]) for s in source["sources"]]


def _link(a: str, type_: str, b: str) -> Relationship:
    return Relationship(key=f"{a}|{type_}|{b}", type=type_, from_key=a, to_key=b)


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


@pytest.fixture
def vertical(conn: Connection) -> Connection:
    """One exploited vulnerability in a product; one campaign by a group that two catalogues
    state, done with two techniques and one malware, of which one technique has a mitigation; one
    report about the campaign; and one episode whose text names the group."""
    weakness = _thing(
        "cve-1",
        "Gate bypass",
        "security.weakness",
        props={"number": "CVE-2026-0001", "listed_on": "2026-03-01"},
        identifiers=(("cve", "CVE-2026-0001"),),
    )
    gate = _thing("gate", "Acme Gate", "product", props={"vendor": "Acme", "product": "Gate"})
    _load(
        conn,
        _release([weakness, gate], [_link("cve-1", "security.weakness_in", "gate")]),
        spec=LISTED,
    )
    attack = [
        _thing("storm", "Storm", "security.campaign", props={"last_seen": "2026-02-01"}),
        _thing("bears", "Bears", "security.group", identifiers=(("mitre-attack", "G9001"),)),
        _thing("t1", "Phishing", "security.technique"),
        _thing("t2", "Remote services", "security.technique"),
        _thing("worm", "Worm", "security.malware"),
        _thing("m1", "Train people", "security.mitigation"),
    ]
    stated = [
        _link("storm", "security.attributed_to", "bears"),
        _link("storm", "security.uses", "t1"),
        _link("storm", "security.uses", "t2"),
        _link("storm", "security.uses", "worm"),
        _link("m1", "security.mitigates", "t1"),
    ]
    _load(conn, _release(attack, stated), spec=ATTACK)
    twin = _thing("bears-x", "BEARS", "security.group", identifiers=(("mitre-attack", "G9001"),))
    _load(conn, _release([twin]), spec=ACTORS)
    report = _thing(
        "r1",
        "Storm, taken apart",
        "security.report",
        props={"published": "2026-02-20", "url": "https://reports.test/storm"},
    )
    storm = _thing("storm", "Storm", "security.campaign", props={"last_seen": "2026-02-01"})
    _load(conn, _release([report, storm], [_link("r1", "security.covers", "storm")]), spec=LIBRARY)
    for spec in (LISTED, ATTACK, ACTORS, LIBRARY):
        _show(conn, spec=spec)
    same.rebuild(conn, ORDER)
    corpus = Corpus(conn)
    made = insert(entities).values(**entity_row("org:bears", "Bears"))
    corpus.e["org:bears"] = conn.execute(made.returning(entities.c.entity_id)).scalar_one()
    episode, _ = corpus.item("cq", datetime(2026, 2, 25, tzinfo=timezone.utc))
    corpus.mention(episode, "org:bears")
    return conn


def _neighbours(conn: Connection, natural_id: str) -> set[tuple[str, str, str]]:
    found = knowledge.neighbourhood(conn, natural_id)
    assert found is not None
    return {(e["type"], e["from"], e["to"]) for e in found["edges"]}


def test_1_what_an_exploited_vulnerability_bears_on(vertical: Connection) -> None:
    got = exposure.attack(vertical, VULN, **ADMIN)
    assert (got["core"], got["known_on"], got["known_as"]) == (
        "condition",
        "2026-03-01",
        "listed on",
    )
    (on,) = got["struck"]
    assert (on["id"], on["label"], on["relationship"]) == (PRODUCT, "Acme Gate", "is a weakness in")
    assert _said(on) == [("Exploited vulnerabilities", "v1")]
    # The same in the search, by its number, and in the graph.
    assert [t["id"] for t in knowledge.find(vertical, "CVE-2026-0001")] == [VULN]
    assert ("security.weakness_in", VULN, PRODUCT) in _neighbours(vertical, VULN)
    listed = exposure.attacks(vertical, touching=False, q="gate bypass", **ADMIN)["attacks"]
    assert [(a["id"], a["struck"]) for a in listed] == [(VULN, ["Acme Gate"])]


def test_2_who_is_behind_a_campaign_and_what_it_used(vertical: Connection) -> None:
    got = exposure.attack(vertical, CAMPAIGN, **ADMIN)
    (behind,) = got["behind"]
    assert (behind["id"], behind["label"]) == (GROUP, "Bears")
    assert _said(behind) == [("Attack catalogue", "v1")]
    assert got["used"] == [
        {"label": "Malware", "names": ["Worm"]},
        {"label": "Techniques", "names": ["Phishing", "Remote services"]},
    ]
    # No catalogue of the fixture says what the campaign went through: nobody is derived.
    assert got["struck"] == [] and got["at_risk"] == []
    # The same in the graph, where the group is one entity of two catalogues.
    assert ("security.attributed_to", CAMPAIGN, GROUP) in _neighbours(vertical, CAMPAIGN)
    (found,) = knowledge.find(vertical, "bears")
    assert (found["id"], found["datasets"]) == (GROUP, ["Attack catalogue", "Actor catalogue"])


def test_3_what_counters_its_techniques(vertical: Connection) -> None:
    got = exposure.attack(vertical, CAMPAIGN, **ADMIN)
    (measure,) = got["measures"]
    # One of the three ways it was done has a stated counter: coverage, not a promise.
    assert (measure["label"], measure["against"], got["ways"]) == ("Train people", 1, 3)
    assert _said(measure) == [("Attack catalogue", "v1")]
    assert ("security.mitigates", "object:test:m1", "object:test:t1") in _neighbours(
        vertical, "object:test:t1"
    )
    assert [t["id"] for t in knowledge.find(vertical, "train people")] == ["object:test:m1"]


def test_4_where_it_is_documented(vertical: Connection) -> None:
    got = exposure.attack(vertical, CAMPAIGN, **ADMIN)
    assert got["documented"]["count"] == 1
    (report,) = got["documented"]["documents"]
    assert (report["label"], report["published"], report["url"]) == (
        "Storm, taken apart",
        "2026-02-20",
        "https://reports.test/storm",
    )
    assert _said(report) == [("Report library", "v1")]
    # In content: the episode names the group that is said to be behind it, by name alone.
    assert got["mentioned"]["count"] == 1
    (episode,) = got["mentioned"]["items"]
    assert (episode["title"], episode["published"], episode["names"]) == (
        "Episode cq",
        "2026-02-25",
        ["Bears"],
    )
    assert ("security.covers", "object:test:r1", CAMPAIGN) in _neighbours(vertical, CAMPAIGN)
    assert [t["id"] for t in knowledge.find(vertical, "storm, taken apart")] == ["object:test:r1"]


def test_every_question_is_proven_here_or_says_what_is_missing() -> None:
    questions = competency_questions()["security"]
    # As the shipped module of the ontology asks them: nothing here is declared in code.
    module = next(m for m in ontology.shipped() if m.name == "security")
    assert questions == module.questions and len(questions) == 6
    assert [q.number for q in questions] == list(range(1, len(questions) + 1))
    for q in questions:
        if q.closed:
            assert callable(globals().get(q.test)), f"question {q.number} names no test here"
            assert not q.gap
        else:
            assert q.gap and not q.test, f"question {q.number} is open and says nothing of why"
    proven = {name for name in globals() if name.startswith("test_") and name[5:6].isdigit()}
    assert proven == {q.test for q in questions if q.closed}


def test_expected_answers_are_asked_of_what_is_loaded(vertical: Connection) -> None:
    """The check on real data, run here on the fixture: a row holds or says what was found."""
    asked = [
        {"ask": "bears_on", "number": "CVE-2026-0001", "expect": ["Acme", "Gate"]},
        {"ask": "bears_on", "number": "CVE-2026-0001", "expect": ["Other product"]},
        {"ask": "behind", "name": "Storm", "expect": ["Bears"]},
        {"ask": "used", "name": "Storm", "expect": ["Worm", "Phishing"]},
        {"ask": "used", "name": "Storm", "expect": ["Nothing such"]},
        {"ask": "countered", "name": "Storm", "at_least": 1},
        {"ask": "countered", "name": "Storm", "at_least": 2},
        {
            "ask": "one",
            "name": "Bears",
            "entity_type": "security.group",
            "datasets": ["Attack catalogue", "Actor catalogue"],
        },
        {"ask": "behind", "name": "No such event", "expect": ["Bears"]},
    ]
    got = knowledge_expect.check(vertical, asked)
    assert (got["asked"], got["hold"]) == (9, 5)
    assert [r["holds"] for r in got["rows"]] == [
        True,
        False,
        True,
        True,
        False,
        True,
        False,
        True,
        False,
    ]
    assert got["rows"][1]["found"] == ["Acme Gate"] and got["rows"][-1]["found"] == []
    with pytest.raises(knowledge_expect.BadExpectation, match="asks 'guess'"):
        knowledge_expect.check(vertical, [{"ask": "guess"}])
    with pytest.raises(knowledge_expect.BadExpectation, match="has no 'expect'"):
        knowledge_expect.check(vertical, [{"ask": "behind", "name": "Storm"}])


def test_the_shipped_expectations_can_be_read_and_each_asks_something_known(tmp_path: Any) -> None:
    shipped = knowledge_expect.rows()
    assert len(shipped) >= 10 and {r["ask"] for r in shipped} <= set(knowledge_expect._ASKS)
    mine = tmp_path / "mine.yaml"
    mine.write_text("expected:\n  - {ask: behind, name: X, expect: [Y]}\n")
    assert knowledge_expect.rows(mine) == [{"ask": "behind", "name": "X", "expect": ["Y"]}]
    mine.write_text("rows: []\n")
    with pytest.raises(knowledge_expect.BadExpectation, match="no list `expected`"):
        knowledge_expect.rows(mine)


PAGES = Path(__file__).resolve().parents[4] / "docs" / "architecture" / "corpus" / "verticals"


def test_the_verticals_page_says_what_the_code_declares() -> None:
    """The page is generated. When a type, a source or a question changes, write it again:
    ``podcast_scraper knowledge describe security --inventory <the kept file>``."""
    kept = json.loads((PAGES / "security.inventory.json").read_text(encoding="utf-8"))
    page = (PAGES / "security.md").read_text(encoding="utf-8")
    assert knowledge_describe.describe("security", kept) == page
    # Every type the module declares is in the kept inventory: count again when one is added.
    declared = {n for n in registry().entity_types if n.startswith("security.")}
    assert set(kept["entities"]) == declared
    bare = knowledge_describe.describe("security")
    assert bare.endswith("Nothing was counted.\n") and "## Sources" in bare
    with pytest.raises(knowledge_describe.NoSuchVertical):
        knowledge_describe.describe("nothing")


def test_the_inventory_counts_what_shown_datasets_hold(vertical: Connection) -> None:
    counted = knowledge_describe.inventory(vertical, "security")
    assert counted["entities"]["security.group"] == 2
    assert counted["entities"]["security.technique"] == 2
    assert counted["entities"]["security.tool"] == 0
    assert counted["relationships"]["security.uses"] == 3
    assert counted["relationships"]["security.went_through"] == 0
    assert counted["joined"] == {"entities": 2, "sets": 1}
    _show(vertical, "no", spec=ATTACK)
    assert knowledge_describe.inventory(vertical, "security")["entities"]["security.group"] == 1


def test_expectations_in_a_file_that_is_not_text_are_refused_in_words(tmp_path: Any) -> None:
    mine = tmp_path / "mine.yaml"
    mine.write_bytes(b"\xff\xfe\x00expected")
    with pytest.raises(knowledge_expect.BadExpectation, match="cannot be read as text"):
        knowledge_expect.rows(mine)
