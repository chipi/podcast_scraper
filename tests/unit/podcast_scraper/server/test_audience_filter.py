"""RFC-138 §6.1: the audience filter narrows for an admin only, and an item says its audience to
an admin only."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.audience_filter import audience_for, keeps, narrowed

pytestmark = pytest.mark.unit


@dataclass(frozen=True)
class _Row:
    name: str
    audience: str


ROWS = [_Row("a", "public"), _Row("b", "review"), _Row("c", "public")]


@pytest.mark.parametrize(
    ("audience", "names"),
    [("all", ["a", "b", "c"]), ("review", ["b"]), ("public", ["a", "c"])],
)
def test_an_admin_narrows_by_audience(audience: str, names: list[str]) -> None:
    kept = narrowed(ROWS, audience, Viewer.ADMIN)  # type: ignore[arg-type]
    assert [r.name for r in kept] == names


@pytest.mark.parametrize("audience", ["all", "review", "public"])
def test_for_the_public_it_changes_nothing(audience: str) -> None:
    public_rows = [r for r in ROWS if r.audience == "public"]
    assert narrowed(public_rows, audience, Viewer.PUBLIC) == public_rows  # type: ignore[arg-type]


def test_an_item_says_its_audience_to_an_admin_only() -> None:
    assert audience_for(Viewer.ADMIN, "review") == "review"
    assert audience_for(Viewer.ADMIN, "public") == "public"
    assert audience_for(Viewer.PUBLIC, "review") is None
    assert audience_for(Viewer.PUBLIC, "public") is None


def test_keeps_reads_a_bare_value_as_narrowed_reads_a_row() -> None:
    assert keeps("review", "review", Viewer.ADMIN)
    assert not keeps("public", "review", Viewer.ADMIN)
    assert keeps(None, "public", Viewer.ADMIN) is False
    assert keeps("review", "public", Viewer.PUBLIC)
