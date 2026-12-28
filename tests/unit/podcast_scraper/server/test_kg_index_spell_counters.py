"""``_spell`` builds a spelling cell's ``Counter`` once, when the cell is new (batch 5 row 11).

``cell.setdefault(cid, Counter())`` built a ``Counter`` on every note that passed the item's seen
check, whether or not the cell existed: 149,688 of them in one cold build on the X3 clone, profiled
at 0.74 s, where only a new cell needs one. The spellings and refs ``_spell`` leaves are pinned here
for a fixture of items naming the same entities under second spellings."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from podcast_scraper.server import kg_index
from podcast_scraper.server.schemas import AppEntity, AppEntityRef, AppTopic

pytestmark = pytest.mark.unit

ADA = AppEntity(id="person:ada", name="Ada Lane", kind="person")
ACME = AppEntity(id="org:acme", name="Acme", kind="org")
TIDES = AppTopic(id="topic:tides", label="Tides")
#: The same topic as an item wrote it: its written spelling is noted under the shown topic.
TIDES_WRITTEN = AppTopic(id="topic:tide", label="The Tide")
OTHERS = {"topic:tide": "topic:tides"}
#: The same person under a second spelling, written two ways that fold alike: the spelling's ref
#: is the first item's label, kept when a later item writes it otherwise.
ADA_SHORT = AppEntity(id="person:ada", name="Ada L.", kind="person")
ADA_BANG = AppEntity(id="person:ada", name="Ada L!", kind="person")


def _spelled() -> tuple[dict[str, Any], dict[str, AppEntityRef]]:
    spellings: dict[str, Any] = {}
    refs: dict[str, AppEntityRef] = {}
    kg_index._spell(spellings, refs, "episode", [ADA], [ACME], [TIDES], [TIDES], OTHERS)
    kg_index._spell(
        spellings, refs, "news_article", [ADA], [ACME], [TIDES], [TIDES_WRITTEN], OTHERS
    )
    kg_index._spell(spellings, refs, "episode", [ADA_SHORT], [], [], [], OTHERS)
    kg_index._spell(spellings, refs, "episode", [ADA_BANG], [], [], [], OTHERS)
    return spellings, refs


def test_the_spellings_and_refs_are_the_ones_resolve_reads() -> None:
    spellings, refs = _spelled()
    assert spellings == {
        "person": {
            "ada lane": {"person:ada": Counter({"episode": 1, "news_article": 1})},
            "ada l": {"person:ada": Counter({"episode": 2})},
        },
        "organization": {"acme": {"org:acme": Counter({"episode": 1, "news_article": 1})}},
        "topic": {
            "tides": {"topic:tides": Counter({"episode": 1, "news_article": 1})},
            "the tide": {"topic:tides": Counter({"news_article": 1})},
        },
    }
    assert refs == {
        "person|person:ada": AppEntityRef(id="person:ada", kind="person", label="Ada Lane"),
        "person|ada l|person:ada": AppEntityRef(id="person:ada", kind="person", label="Ada L."),
        "organization|org:acme": AppEntityRef(id="org:acme", kind="organization", label="Acme"),
        "topic|topic:tides": AppEntityRef(id="topic:tides", kind="topic", label="Tides"),
    }


def test_a_cell_gets_one_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[int] = []

    class Counted(Counter):  # type: ignore[type-arg]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            built.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(kg_index, "Counter", Counted)
    spellings, _refs = _spelled()
    cells = sum(len(by_norm) for kind in spellings.values() for by_norm in kind.values())
    assert cells == 5
    assert len(built) == cells
