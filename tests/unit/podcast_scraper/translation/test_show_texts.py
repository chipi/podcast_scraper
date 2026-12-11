"""``show.translation.json``'s reader rule and Apple's categories (#2776)."""

from __future__ import annotations

import pytest

from podcast_scraper.translation.show_texts import (
    APPLE_CATEGORIES,
    apple_category,
    english_of,
    source_sha256,
)

pytestmark = pytest.mark.unit


def _doc(field: str, source: str, english: str) -> dict:
    return {f"{field}_en": english, f"{field}_source_sha256": source_sha256(source)}


def test_the_english_is_used_for_the_source_it_was_made_from() -> None:
    doc = _doc("title", "Sesiones de Sendero", "Trail Sessions")
    assert english_of("title", "Sesiones de Sendero", doc) == "Trail Sessions"
    # The hash is over the stripped text, as the rows store it.
    assert english_of("title", "  Sesiones de Sendero \n", doc) == "Trail Sessions"


def test_a_changed_source_is_served_until_the_next_run_translates_it() -> None:
    doc = _doc("title", "Sesiones de Sendero", "Trail Sessions")
    assert english_of("title", "Sesiones del Sendero", doc) is None


def test_no_english_an_english_equal_to_the_source_or_no_file_is_the_source() -> None:
    assert english_of("title", "Radio Ambulante", _doc("title", "Radio Ambulante", "")) is None
    assert english_of("title", "El Hilo", _doc("title", "El Hilo", "El Hilo")) is None
    assert english_of("title", "El Hilo", None) is None
    assert english_of("title", None, _doc("title", "El Hilo", "The Thread")) is None
    assert english_of("licence", "x", _doc("licence", "x", "y")) is None


def test_apple_categories_are_matched_whatever_their_case_and_and() -> None:
    assert apple_category("Society & Culture") == "Society & Culture"
    assert apple_category("society and culture") == "Society & Culture"
    assert apple_category("  Kids  &  Family. ") == "Kids & Family"
    assert apple_category("TV & Film") == "TV & Film"
    assert apple_category("Sociedad y cultura") is None
    assert apple_category("") is None
    assert apple_category(None) is None


def test_every_apple_category_names_itself_once() -> None:
    assert len(set(APPLE_CATEGORIES)) == len(APPLE_CATEGORIES)
    assert all(apple_category(name) == name for name in APPLE_CATEGORIES)


def test_no_source_has_no_hash() -> None:
    assert source_sha256(None) is None
    assert source_sha256("   ") is None
    assert source_sha256(" a ") == source_sha256("a")
