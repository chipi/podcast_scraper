"""The things of the loaded datasets as the joining rules read them, on the test database. Every
test rolls its transaction back."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection

from podcast_scraper.db import knowledge_members
from podcast_scraper.db.settings import normalize_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_knowledge import (
    _load,
    _release,
    _show,
    _thing,
    OTHER,
    SPEC,
)

pytestmark = pytest.mark.unit

THIRD = replace(SPEC, dataset_id="third", title="Third")
GROUP, MALWARE = "security.group", "security.malware"


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


def test_a_thing_is_read_once_with_all_that_its_datasets_say(conn: Connection) -> None:
    turla = _thing(
        "turla", "Turla", GROUP, props={"aliases": ["Snake", 7]}, identifiers=(("n", "G1"),)
    )
    loki = _thing("loki", "LokiBot", MALWARE, props={"platforms": ["Android"]})
    gone = _thing("gone", "Gone", GROUP, retired=True)
    _load(conn, _release([turla, loki, gone]))
    # The same id in a second dataset, under another name; and a dataset that is not shown.
    _load(conn, _release([_thing("turla", "Venomous Bear", GROUP)]), spec=OTHER)
    _load(conn, _release([_thing("hidden", "Turla", GROUP)]), spec=THIRD)
    assert knowledge_members.members(conn) == []
    _show(conn)
    _show(conn, spec=OTHER)
    found = {m.id.rsplit(":", 1)[1]: m for m in knowledge_members.members(conn)}
    assert set(found) == {"turla", "loki"}
    one = found["turla"]
    assert one.datasets == ("test/catalogue", "test/other") and one.label == "Turla"
    assert one.names == ("Snake", "Venomous Bear") and one.numbers == (("n", "G1"),)
    assert (found["loki"].platforms, found["loki"].entity_type) == (("Android",), MALWARE)


def test_the_report_says_what_is_one_what_is_held_and_what_is_proposed(conn: Connection) -> None:
    first = [
        _thing("a", "Turla", GROUP, identifiers=(("n", "G1"),)),
        _thing("c", "Akira", MALWARE, props={"aliases": ["Megazord"]}),
    ]
    second = [
        _thing("b", "TURLA", GROUP, identifiers=(("n", "G1"),)),
        _thing("d", "Megazord", MALWARE),
    ]
    _load(conn, _release(first))
    _load(conn, _release(second), spec=OTHER)
    _show(conn)
    _show(conn, spec=OTHER)
    got = knowledge_members.report(conn, order=["test/other"])
    assert (got["entities"], got["joined_sets"], got["entities_in_them"]) == (4, 1, 2)
    assert got["by_rule"] == {"name+number": 1} and got["by_kind"] == {GROUP: 1}
    assert got["largest"] == [["Turla (test/catalogue)", "TURLA (test/other)"]]
    assert got["held"] == {"count": 0, "such_as": []}
    assert got["proposed"]["by_reason"] == {"another name they both go by": 1}
    assert got["proposed"]["such_as"][0]["entities"] == [
        "Akira (test/catalogue)",
        "Megazord (test/other)",
    ]
    doc = knowledge_members.evidence(conn)
    assert doc["version"] == 1 and doc["alias_rule"]["rule"] == "reference-joins/2"
    assert [(e["source"], e["releases"]) for e in doc["groups"]] == [
        ("alias", {"test/catalogue": "1:v1", "test/other": "1:v1"}),
        ("identifier", {"test/catalogue": "1:v1", "test/other": "1:v1"}),
    ]
