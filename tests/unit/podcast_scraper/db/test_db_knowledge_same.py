"""Which entities of different datasets are one, stored and applied, on the test database. Every
test rolls its transaction back."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.engine import Connection

from podcast_scraper.db import knowledge, knowledge_same as same
from podcast_scraper.db.corpus_entities import entity_row
from podcast_scraper.db.schema import entities, entity_same, entity_same_decisions
from podcast_scraper.db.settings import normalize_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_knowledge import (
    _load,
    _release,
    _show,
    _thing,
    _uses,
    OTHER,
)

pytestmark = pytest.mark.unit

GROUP, MALWARE = "security.group", "security.malware"
ORDER = ["test/catalogue", "test/other"]
A, B, AKIRA, AKIRA_TOO, KAZUAR, CARBON = (f"object:test:{k}" for k in "abcdef")


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


def _two_catalogues(conn: Connection) -> None:
    """Turla and Akira, each stated by two catalogues under ids of their own; each catalogue
    says that Turla uses its Akira, and the second that it uses Kazuar. Carbon is in the first
    alone, and nothing is said of it."""
    first = [
        _thing("a", "Turla", GROUP, identifiers=(("n", "G1"),)),
        _thing("c", "Akira", MALWARE, identifiers=(("m", "S1"),)),
        _thing("f", "Carbon", MALWARE),
    ]
    second = [
        _thing("b", "TURLA", GROUP, identifiers=(("n", "G1"),), props={"aliases": ["Snake"]}),
        _thing("d", "Akira ransomware", MALWARE, identifiers=(("m", "S1"),)),
        _thing("e", "Kazuar", MALWARE),
    ]
    _load(conn, _release(first, [_uses("a", "c")]))
    _load(conn, _release(second, [_uses("b", "d"), _uses("b", "e")]), spec=OTHER)
    _show(conn)
    _show(conn, spec=OTHER)


def _edges(found: Any) -> list[tuple[str, str, str, list[str]]]:
    return sorted(
        (e["type"], e["from"], e["to"], [s["dataset"] for s in e["sources"]])
        for e in found["edges"]
    )


def test_what_two_catalogues_state_of_one_entity_is_read_as_one(conn: Connection) -> None:
    _two_catalogues(conn)
    before = knowledge.find(conn, "turla")
    assert [t["id"] for t in before] == [A, B]
    stored = same.rebuild(conn, ORDER)
    assert (stored["sets"], stored["entities_in_them"], stored["newly_joined"]) == (2, 4, 4)
    (found,) = knowledge.find(conn, "turla")
    assert (found["id"], found["label"], found["datasets"]) == (A, "Turla", ["Catalogue", "Other"])
    # Found by a name that only the second catalogue gives: still the one entity.
    (by_alias,) = knowledge.find(conn, "snake")
    assert (by_alias["id"], by_alias["label"]) == (A, "Turla")
    whole = knowledge.neighbourhood(conn, A)
    assert whole is not None and (whole["id"], whole["asked"]) == (A, A)
    head = next(n for n in whole["nodes"] if n["id"] == A)
    assert [s["dataset"] for s in head["sources"]] == ["Catalogue", "Other"]
    (twin,) = head["same"]
    assert (twin["id"], twin["label"], twin["datasets"]) == (B, "TURLA", ["Other"])
    assert twin["props"] == {"aliases": ["Snake"]}
    assert {(w["rule"], w["with"]) for w in twin["why"]} == {("name", A), ("number", A)}
    # Its relationships are those of both members, and the two Akiras are one neighbour.
    assert _edges(whole) == [
        ("security.uses", A, AKIRA, ["Catalogue", "Other"]),
        ("security.uses", A, KAZUAR, ["Other"]),
    ]
    assert sorted(n["id"] for n in whole["nodes"]) == [A, AKIRA, KAZUAR]
    # Asked by the other catalogue's id, it is the same answer under the id that is shown.
    by_twin = knowledge.neighbourhood(conn, B)
    assert by_twin is not None and (by_twin["id"], by_twin["asked"]) == (A, B)
    assert _edges(by_twin) == _edges(whole)
    # From the other end, both catalogues' group is one neighbour.
    back = knowledge.neighbourhood(conn, AKIRA_TOO)
    assert back is not None and back["id"] == AKIRA
    assert _edges(back) == [("security.uses", A, AKIRA, ["Catalogue", "Other"])]


def test_a_number_leads_to_the_one_entity(conn: Connection) -> None:
    _two_catalogues(conn)
    same.rebuild(conn, ["test/other", "test/catalogue"])
    got = knowledge.numbered(conn, "n", "G1")
    # The second catalogue is first in the order: its entity is the one shown.
    assert got is not None and got["id"] == B
    assert [t["id"] for t in knowledge.find(conn, "akira")] == [AKIRA_TOO]


def test_nothing_of_a_dataset_that_is_not_shown_is_carried_out(conn: Connection) -> None:
    _two_catalogues(conn)
    same.rebuild(conn, ["test/other", "test/catalogue"])
    _show(conn, "no", spec=OTHER)
    # The stored joins are not rebuilt: the reader leaves the hidden members out by itself.
    (found,) = knowledge.find(conn, "turla")
    assert (found["id"], found["label"], found["datasets"]) == (A, "Turla", ["Catalogue"])
    assert knowledge.find(conn, "snake") == [] and knowledge.neighbourhood(conn, B) is None
    whole = knowledge.neighbourhood(conn, A)
    assert whole is not None and whole["id"] == A
    (head,) = [n for n in whole["nodes"] if n["id"] == A]
    assert "same" not in head and [s["dataset"] for s in head["sources"]] == ["Catalogue"]
    assert _edges(whole) == [("security.uses", A, AKIRA, ["Catalogue"])]


def test_a_persons_word_joins_keeps_apart_and_can_be_taken_back(conn: Connection) -> None:
    _two_catalogues(conn)
    # No rule joins Carbon and Kazuar; a person does.
    said = same.decide(conn, CARBON, KAZUAR, kind=same.SAME, reviewer="ann", reason="one family")
    assert said == {"a": KAZUAR, "b": CARBON, "kind": "same", "reviewer": "ann"}
    same.rebuild(conn, ORDER)
    whole = knowledge.neighbourhood(conn, KAZUAR)
    assert whole is not None and whole["id"] == CARBON
    head = next(n for n in whole["nodes"] if n["id"] == CARBON)
    assert {t["id"]: {w["rule"] for w in t["why"]} for t in head["same"]} == {KAZUAR: {"person"}}
    # A person's word does not join two entities of one catalogue behind their back: Kazuar and
    # the second catalogue's Akira are two, so Kazuar and the first one's Akira are held.
    same.decide(conn, KAZUAR, AKIRA, kind=same.SAME, reviewer="ann")
    assert same.rebuild(conn, ORDER)["held"] == 1
    assert [t["id"] for t in knowledge.find(conn, "akira")] == [AKIRA, AKIRA_TOO]
    same.withdraw(conn, KAZUAR, AKIRA, by="ann")
    same.rebuild(conn, ORDER)
    # Kept apart on a person's word, against the number and the name; the newer word stands.
    same.decide(conn, A, B, kind=same.APART, reviewer="bob")
    stored = same.rebuild(conn, ORDER)
    assert stored["no_longer_joined"] == 2
    assert [t["id"] for t in knowledge.find(conn, "turla")] == [A, B]
    assert [(d["a"], d["kind"], d["reviewer"]) for d in same.decisions(conn)] == [
        (A, "apart", "bob"),
        (KAZUAR, "same", "ann"),
    ]
    assert same.withdraw(conn, B, A, by="ann") is True
    assert same.withdraw(conn, B, A, by="ann") is False
    assert same.rebuild(conn, ORDER)["newly_joined"] == 2
    assert [t["id"] for t in knowledge.find(conn, "turla")] == [A]
    # What was decided stays on record with who took it back.
    d = entity_same_decisions
    kept = conn.execute(select(d.c.kind, d.c.withdrawn_by).where(d.c.a == A)).all()
    assert [tuple(r) for r in kept] == [("apart", "ann")]


@pytest.mark.parametrize(
    "a, b, kind, reviewer, why",
    [
        (A, A, "same", "ann", "two different entities"),
        (A, B, "maybe", "ann", "'same' or 'apart'"),
        (A, B, "same", " ", "names who made it"),
        (A, "object:test:nobody", "same", "ann", "no such entity: object:test:nobody"),
    ],
)
def test_a_decision_that_says_too_little_is_refused(
    conn: Connection, a: str, b: str, kind: str, reviewer: str, why: str
) -> None:
    _two_catalogues(conn)
    with pytest.raises(same.DecisionRefused, match=why):
        same.decide(conn, a, b, kind=kind, reviewer=reviewer)
    assert conn.execute(select(entity_same_decisions.c.decision_id)).all() == []


def test_a_rebuild_replaces_what_was_stored(conn: Connection) -> None:
    _two_catalogues(conn)
    same.rebuild(conn, ORDER)
    # The second catalogue drops its Akira: the set is gone at the next rebuild.
    kept = [
        _thing("b", "TURLA", GROUP, identifiers=(("n", "G1"),), props={"aliases": ["Snake"]}),
        _thing("e", "Kazuar", MALWARE),
    ]
    _load(conn, _release(kept, [_uses("b", "e")], day=2), raw="again", spec=OTHER, allow_loss=True)
    stored = same.rebuild(conn, ORDER)
    # The load itself dropped the set of the entity it took away: the rebuild finds one set.
    assert (stored["sets"], stored["no_longer_joined"], stored["newly_joined"]) == (1, 0, 0)
    rows = conn.execute(select(entity_same.c.natural_id, entity_same.c.shown)).all()
    assert sorted(tuple(r) for r in rows) == [(A, A), (B, A)]


def test_a_texts_entity_is_offered_the_catalogue_entity_of_its_name(conn: Connection) -> None:
    _two_catalogues(conn)
    same.rebuild(conn, ORDER)
    written = [
        ("org:turla", "  TURLA "),
        ("org:snake", "Snake"),
        ("object:turla", "Turla"),
        ("topic:turla", "Turla"),
        ("object:akira", "akira"),
        ("org:turla-group", "Turla group"),
    ]
    for natural_id, label in written:
        conn.execute(insert(entities).values(**entity_row(natural_id, label)))
    assert knowledge.possibly(conn, "org:turla") == [
        {"id": A, "entity_type": GROUP, "label": "Turla", "datasets": ["Catalogue", "Other"]}
    ]
    # By another name it goes by, in either catalogue.
    assert [p["id"] for p in knowledge.possibly(conn, "org:snake")] == [A]
    # The type has to fit: a group is no object, malware is one, and a topic is no entity.
    assert knowledge.possibly(conn, "object:turla") == []
    assert knowledge.possibly(conn, "topic:turla") == []
    assert [p["id"] for p in knowledge.possibly(conn, "object:akira")] == [AKIRA]
    # The whole name and nothing less or more; and nothing for what is not a text's entity.
    assert knowledge.possibly(conn, "org:turla-group") == []
    assert knowledge.possibly(conn, "org:nobody") == [] and knowledge.possibly(conn, A) == []
    # It is asked each time and stored nowhere: hide the catalogues and it is gone.
    _show(conn, "no")
    _show(conn, "no", spec=OTHER)
    assert knowledge.possibly(conn, "org:turla") == []


def test_a_decision_is_taken_on_ids_in_any_letter_case(conn: Connection) -> None:
    """The pair is kept in one order, the same in the code and in the table's own check."""
    _load(conn, _release([_thing("CVE-1", "Fault", GROUP), _thing("apache", "Apache", GROUP)]))
    _show(conn)
    upper, lower = "object:test:CVE-1", "object:test:apache"
    said = same.decide(conn, lower, upper, kind=same.SAME, reviewer="ann")
    assert (said["a"], said["b"]) == (upper, lower)
    assert same.rebuild(conn, ORDER)["sets"] == 1
    assert same.withdraw(conn, upper, lower, by="ann") is True


def test_a_join_that_rests_on_a_hidden_dataset_is_dropped_with_it(conn: Connection) -> None:
    """Turla and Waterbug share nothing but a third catalogue's entry, which has a number of each.
    Hide that catalogue and they are two again, at once; show it again and rebuild, and one."""
    third = replace(OTHER, dataset_id="third", title="Third")
    _load(conn, _release([_thing("a", "Turla", GROUP, identifiers=(("m", "G1"),))]))
    _load(conn, _release([_thing("b", "Waterbug", GROUP, identifiers=(("k", "G2"),))]), spec=OTHER)
    both = _thing("c", "Snake", GROUP, identifiers=(("m", "G1"), ("k", "G2")))
    _load(conn, _release([both]), spec=third)
    for spec in (None, OTHER, third):
        _show(conn, **({"spec": spec} if spec else {}))
    assert same.rebuild(conn, ORDER)["entities_in_them"] == 3
    assert [t["id"] for t in knowledge.find(conn, "waterbug")] == [A]
    _show(conn, "no", spec=third)
    # Not rebuilt yet: the set that held the hidden entity is gone, and nothing of it is told.
    assert [t["id"] for t in knowledge.find(conn, "waterbug")] == [B]
    whole = knowledge.neighbourhood(conn, A)
    assert whole is not None and "same" not in whole["nodes"][0]
    assert same.rebuild(conn, ORDER)["sets"] == 0
    _show(conn, spec=third)
    assert same.rebuild(conn, ORDER)["entities_in_them"] == 3


def test_a_set_that_held_an_entity_a_load_took_away_is_dropped(conn: Connection) -> None:
    _two_catalogues(conn)
    same.rebuild(conn, ORDER)
    kept = [_thing("e", "Kazuar", MALWARE)]
    _load(conn, _release(kept, day=2), raw="again", spec=OTHER, allow_loss=True)
    rows = conn.execute(select(entity_same.c.natural_id)).scalars().all()
    assert rows == []
    assert [t["id"] for t in knowledge.find(conn, "turla")] == [A]


def test_a_search_for_one_type_shows_the_entity_of_that_type(conn: Connection) -> None:
    """A tool and a malware of one name are one entity; asked for tools, the tool is shown."""
    _load(conn, _release([_thing("m", "Mimikatz", MALWARE)]))
    _load(conn, _release([_thing("t", "Mimikatz", "security.tool")]), spec=OTHER)
    _show(conn)
    _show(conn, spec=OTHER)
    assert same.rebuild(conn, ORDER)["sets"] == 1
    (any_type,) = knowledge.find(conn, "mimikatz")
    assert (any_type["id"], any_type["entity_type"]) == ("object:test:m", MALWARE)
    (tool,) = knowledge.find(conn, "mimikatz", entity_type="security.tool")
    assert (tool["id"], tool["entity_type"]) == ("object:test:m", "security.tool")
    assert tool["datasets"] == ["Catalogue", "Other"]
