"""The label rule the GI writer and the corpus checks share (``db/labels.py``)."""

from __future__ import annotations

import re
import unicodedata

import pytest

from podcast_scraper.db.labels import answer_names, comparable, twin_canonical

pytestmark = pytest.mark.unit


def _writers_original(name: str) -> str:
    """``db_write._comparable`` as it was before it moved here, verbatim."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", name).casefold())


CASES = [
    "swyx",
    "Dr Carla Mitchell",
    "Dr. Carla Mitchell",
    "David Tizzard",
    "Tatiana Teixeira",
    "jane  DOE",
    "ＪＡＮＥ　ＤＯＥ",
    "Straße",
    "STRASSE",
    "snake_case-name",
    "Zoë",
    "Zoë",
    "  ",
    "",
    "---",
]


@pytest.mark.parametrize("name", CASES)
def test_comparable_is_the_writers_original_expression(name: str) -> None:
    assert comparable(name) == _writers_original(name)


def test_case_folding_is_casefold_not_lower() -> None:
    assert comparable("Straße") == comparable("STRASSE") == "strasse"


def test_a_speaker_answers_to_its_label_and_its_slug() -> None:
    assert answer_names("Tatiana", "person:tatiana-teixeira") == {"tatiana", "tatianateixeira"}
    assert answer_names("", "person:---") == set()


def test_a_twin_label_names_the_shared_canonical_only() -> None:
    real = (1, "person:jane-doe", "Jane Doe", 1)
    twin = (2, "person:jane-do", "Jane Doe", 1)
    other = (3, "person:jane-doe-2", "Jane Doe", 3)
    assert twin_canonical("JANE DOE", [real, twin]) == 1
    assert twin_canonical("JANE DOE", [real]) is None
    assert twin_canonical("JANE DOE", [real, twin, other]) is None
    assert twin_canonical("Someone", [real, twin]) is None
    assert twin_canonical("", [real, twin]) is None


def test_a_label_one_id_answers_is_not_named_even_when_its_canonical_has_two_ids() -> None:
    """The base writer names a label one id has at write time (``db_write.py:375``); a label that
    reaches one id of a twin pair and not the other is not this repair's to name."""
    real = (1, "person:jane-doe", "Jane Doe", 1)
    odd = (4, "person:jane-d", "Jane D", 1)
    assert twin_canonical("Jane D", [real, odd]) is None
    assert twin_canonical("Jane Doe", [real, odd]) is None
