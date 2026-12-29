"""``iter_kg_entities`` reads the person display once per pass, not per episode (batch 5 row 11).

It called ``person_display(root)`` for every episode with a KG: 3,958 calls in one cold build on the
X3 clone, profiled at 0.23 s, each a cache read returning the same view. The entities it yields are
pinned for three episodes, one naming a joined person whose group spelling the display carries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from podcast_scraper.identity.display import PersonDisplay
from podcast_scraper.server import kg_index

pytestmark = pytest.mark.unit

KGS: dict[str, dict[str, Any]] = {
    "a.kg.json": {
        "nodes": [
            {"id": "person:ada-lane", "type": "Person", "properties": {"name": "Ada Lain"}},
            {"id": "topic:tides", "type": "Topic", "properties": {"label": "Tides"}},
        ]
    },
    "b.kg.json": {
        "nodes": [{"id": "org:acme", "type": "Organization", "properties": {"name": "Acme"}}]
    },
    "c.kg.json": {"nodes": []},
}
VIEW = PersonDisplay({"person:ada-lane": "Ada Lane"})


@pytest.fixture
def displays(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []

    def person_display(root: Path) -> PersonDisplay:
        calls.append(root)
        return VIEW

    monkeypatch.setattr(kg_index, "person_display", person_display)
    monkeypatch.setattr(
        kg_index,
        "served_kg_nodes",
        lambda **_k: {n: KGS[rel]["nodes"] for n, rel in enumerate(KGS, start=1)},
    )
    return calls


def _rows() -> list[Any]:
    return [
        SimpleNamespace(has_kg=True, kg_relative_path=rel, item_id=n)
        for n, rel in enumerate(KGS, start=1)
    ]


def test_the_display_is_read_once_per_pass(tmp_path: Path, displays: list[Path]) -> None:
    list(kg_index.iter_kg_entities(tmp_path, _rows()))
    assert displays == [tmp_path]


def test_the_entities_are_the_ones_each_episode_names(tmp_path: Path, displays: list[Path]) -> None:
    got = [
        (
            row.kg_relative_path,
            [p.name for p in persons],
            [o.name for o in orgs],
            [t.label for t in topics],
        )
        for row, persons, orgs, topics in kg_index.iter_kg_entities(tmp_path, _rows())
    ]
    assert got == [
        ("a.kg.json", ["Ada Lane"], [], ["Tides"]),
        ("b.kg.json", [], ["Acme"], []),
        ("c.kg.json", [], [], []),
    ]
