"""The checker of proposed joins on the test database: which pairs it is asked, what it reads,
and what its kept answers do to the joins. Every test rolls its transaction back."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection

from podcast_scraper import knowledge_check as kc, knowledge_joins as kj
from podcast_scraper.db import knowledge_check as check, knowledge_members, knowledge_same as same
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.knowledge_types import KnownPair, registry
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
LAZARUS, MOONSTONE, SLIVER, SLVR, FIN7, FIN7_TOO, CARBANAK = (f"object:test:{k}" for k in "abcdefg")
MODEL = "test:model"
BANKS = "A group from North Korea that has stolen money from banks since 2009."
BANKS_TOO = "A North Korean actor that steals from banks and exchanges, seen from 2009 on."


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


def _catalogues(conn: Connection, second_says: str = BANKS_TOO, day: int = 1) -> None:
    """Three pairs that share another name and no main one. Lazarus Group and Moonstone Sleet
    each describe themselves. Sliver states no text. FIN7 is one by name in both catalogues, and
    the first lists Carbanak among its names, which is a group of its own in the second."""
    first = [
        _thing(
            "a",
            "Lazarus Group",
            GROUP,
            props={"aliases": ["Moonstone Sleet"], "description": BANKS},
        ),
        _thing("c", "Sliver", MALWARE, props={"aliases": ["Slvr"]}),
        _thing("e", "FIN7", GROUP, props={"aliases": ["Carbanak"], "description": BANKS}),
    ]
    second = [
        _thing("b", "Moonstone Sleet", GROUP, props={"description": second_says}),
        _thing("d", "Slvr", MALWARE, props={"description": "An open framework for red teams."}),
        _thing("f", "FIN7", GROUP, props={"description": "A group that steals card data."}),
        _thing("g", "Carbanak", GROUP, props={"description": "A group that robs banks."}),
    ]
    _load(conn, _release(first, [_uses("a", "c")], day))
    _load(conn, _release(second, [], day), spec=OTHER)
    _show(conn)
    _show(conn, spec=OTHER)
    same.rebuild(conn, ORDER)


def test_only_what_can_be_decided_by_reading_is_asked(conn: Connection) -> None:
    _catalogues(conn)
    questions, settled, stale, passed = check.pending(conn, MODEL, ORDER)
    assert [(q.a, q.b, q.why) for q in questions] == [
        (LAZARUS, MOONSTONE, "another name they both go by")
    ]
    asked = questions[0]
    # The rule is the one the kind's module declares for a reader.
    assert asked.rule == registry().same_by_reading(GROUP) and "same actor" in asked.rule
    # What each dataset says, each property in its declared words; and what it is related to.
    assert asked.first.says == (
        kc.Said(
            "Catalogue",
            "Lazarus Group",
            (("Also called", "Moonstone Sleet"), ("Description", BANKS)),
        ),
    )
    assert asked.second.says == (
        kc.Said("Other", "Moonstone Sleet", (("Description", BANKS_TOO),)),
    )
    assert [names for _words, names in asked.first.near] == [("Sliver",)]
    assert asked.read_hash == kc.read_hash(asked.rule, asked.why, asked.first, asked.second, MODEL)
    # Sliver states no text: the answer is "cannot tell" and nobody is asked.
    assert [(r["a"], r["b"], r["answer"], r["checker"]) for r in settled] == [
        (SLIVER, SLVR, kc.CANNOT_TELL, kc.BY_RULE)
    ]
    # FIN7 and Carbanak: a "same" would put two groups of one catalogue into a set.
    assert passed == {
        "joining would break a limit of the rules": 1,
        "one of them states nothing to read": 1,
    }


def test_a_kept_same_joins_and_the_same_question_is_not_asked_again(conn: Connection) -> None:
    _catalogues(conn)
    questions, settled, _stale, _passed = check.pending(conn, MODEL, ORDER)
    rows = [check.answered(questions[0], kc.SAME, "both rob banks since 2009", MODEL), *settled]
    assert check.record(conn, rows) == 2
    stored = same.rebuild(conn, ORDER)
    assert stored["newly_joined"] == 2
    _things, found = knowledge_members.found(conn, ORDER)
    joined = {j.ids: j.reasons for j in found.joined}
    assert joined[(LAZARUS, MOONSTONE)] == (kj.Reason(LAZARUS, MOONSTONE, kj.CHECKED, "read"),)
    # A "cannot tell" joins nothing.
    assert (SLIVER, SLVR) not in joined
    again, settled_again, stale, passed = check.pending(conn, MODEL, ORDER)
    assert (again, settled_again, stale) == ([], [], [])
    assert passed["answered already"] == 2
    kept = {(r["a"], r["b"]): r for r in check.answers(conn)}
    assert kept[LAZARUS, MOONSTONE]["reason"] == "both rob banks since 2009"
    assert kept[LAZARUS, MOONSTONE]["question"] == kc.QUESTION
    # Another checker is another question.
    other, _settled, stale, _passed = check.pending(conn, "test:another", ORDER)
    assert [(q.a, q.b) for q in other] == [(LAZARUS, MOONSTONE)]
    # And the answer of the first one is stale for it: it is taken away before it is asked.
    assert stale == [(LAZARUS, MOONSTONE)]


def test_a_changed_text_is_asked_again_and_a_new_answer_replaces_the_old(conn: Connection) -> None:
    _catalogues(conn)
    questions, _settled, _stale, _passed = check.pending(conn, MODEL, ORDER)
    check.record(conn, [check.answered(questions[0], kc.SAME, "as before", MODEL)])
    same.rebuild(conn, ORDER)
    _catalogues(
        conn, second_says="A hospital group in Chile, with no tie to any attack at all.", day=2
    )
    again, _settled, stale, passed = check.pending(conn, MODEL, ORDER)
    # Put in the words it was put in: the earlier answer is not told with the question.
    assert [(q.a, q.b, q.why) for q in again] == [
        (LAZARUS, MOONSTONE, "another name they both go by")
    ]
    assert again[0].read_hash != questions[0].read_hash
    # The kept "same" rests on a text that is gone. It is taken away first, and with it the join:
    # a reply that cannot be read, or a provider that fails, then leaves the two apart.
    assert stale == [(LAZARUS, MOONSTONE)]
    assert passed["kept answers that no longer rest on what is there"] == 1
    assert check.forget(conn, stale) == 1 and check.forget(conn, []) == 0
    assert same.rebuild(conn, ORDER)["no_longer_joined"] == 2
    again, _settled, stale, _passed = check.pending(conn, MODEL, ORDER)
    assert [(q.a, q.b) for q in again] == [(LAZARUS, MOONSTONE)] and stale == []
    check.record(conn, [check.answered(again[0], kc.APART, "a hospital, not an actor", MODEL)])
    assert same.rebuild(conn, ORDER)["no_longer_joined"] == 0
    kept = [r for r in check.answers(conn) if (r["a"], r["b"]) == (LAZARUS, MOONSTONE)]
    assert [r["answer"] for r in kept] == [kc.APART]


def test_a_persons_word_and_a_modules_stand_above_the_checkers(
    conn: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    _catalogues(conn)
    questions, _settled, _stale, _passed = check.pending(conn, MODEL, ORDER)
    check.record(conn, [check.answered(questions[0], kc.SAME, "x", MODEL)])
    assert same.rebuild(conn, ORDER)["newly_joined"] == 2
    same.decide(conn, LAZARUS, MOONSTONE, kind=same.APART, reviewer="ada", reason="a part of it")
    assert same.rebuild(conn, ORDER)["no_longer_joined"] == 2
    # The pair is no longer the rules' to propose: nothing is asked, and the answer is stale.
    none, _settled, stale, _passed = check.pending(conn, MODEL, ORDER)
    assert none == [] and stale == [(LAZARUS, MOONSTONE)]
    same.withdraw(conn, LAZARUS, MOONSTONE, by="ada")
    assert same.rebuild(conn, ORDER)["newly_joined"] == 2
    # A module that knows the two to be two keeps them apart as a person does.
    knows = replace(registry(), known_pairs=(KnownPair(LAZARUS, MOONSTONE, "apart", "read"),))
    monkeypatch.setattr(knowledge_members, "registry", lambda: knows)
    assert same.rebuild(conn, ORDER)["no_longer_joined"] == 2
    # A person who says they are one stands above the module that says they are two.
    same.decide(conn, LAZARUS, MOONSTONE, kind=same.SAME, reviewer="ada")
    assert same.rebuild(conn, ORDER)["newly_joined"] == 2
    same.withdraw(conn, LAZARUS, MOONSTONE, by="ada")
    assert same.rebuild(conn, ORDER)["no_longer_joined"] == 2
    # And one that knows two to be one joins them where no limit is broken.
    knows = replace(registry(), known_pairs=(KnownPair(SLIVER, SLVR, "same", "read"),))
    monkeypatch.setattr(knowledge_members, "registry", lambda: knows)
    same.rebuild(conn, ORDER)
    _things, found = knowledge_members.found(conn, ORDER)
    assert {j.ids: [r.rule for r in j.reasons] for j in found.joined}[(SLIVER, SLVR)] == [
        kj.DECLARED
    ]


def test_an_answer_to_another_version_of_the_question_joins_nothing(conn: Connection) -> None:
    _catalogues(conn)
    questions, _settled, _stale, _passed = check.pending(conn, MODEL, ORDER)
    row = check.answered(questions[0], kc.SAME, "x", MODEL)
    check.record(conn, [{**row, "question": "same-entity/0"}])
    assert same.rebuild(conn, ORDER)["newly_joined"] == 0
    check.record(conn, [row])
    assert same.rebuild(conn, ORDER)["newly_joined"] == 2
