"""An episode's English title and description on its row, the original beside it (#2776): the app
is English, the transcript the only place a listener chooses a language (the operator,
2026-12-10)."""

from __future__ import annotations

from typing import Any

from podcast_scraper.translation.english import with_english

_SOURCE = "Construyendo Senderos Que Duran"
_TRANSLATION = {
    "status": "translated",
    "source_language": "es",
    "title_en": "Building Trails That Last.",
}


def _row(title: str = _SOURCE, **type_attrs: Any) -> tuple[str, dict[str, Any]]:
    return title, {"description": "Lucía Herrera conversa sobre drenaje.", **type_attrs}


def test_the_english_title_is_served_and_the_source_kept_beside_it() -> None:
    title, attrs = with_english(*_row(), _TRANSLATION)
    assert title == "Building Trails That Last"
    assert attrs["title_original"] == _SOURCE


def test_the_english_title_keeps_the_sources_own_final_punctuation() -> None:
    title, _ = with_english("¿Qué es un sendero?", {}, {"title_en": "What is a trail?"})
    assert title == "What is a trail?"
    title, _ = with_english("Senderos.", {}, {"title_en": "Trails."})
    assert title == "Trails."


def test_no_translation_or_no_english_title_leaves_the_row_as_it_is() -> None:
    for translation in (None, {}, {"title_en": None}, {"title_en": "  "}):
        title, attrs = with_english(*_row(), translation)
        assert title == _SOURCE and "title_original" not in attrs


def test_the_english_title_is_kept_whatever_the_transcripts_outcome() -> None:
    """The title is translated apart from the body units (ingestion's review, 2026-12-10)."""
    withdrawn = {**_TRANSLATION, "status": "refused", "english_withdrawn": True}
    assert with_english(*_row(), withdrawn)[0] == "Building Trails That Last"


def test_the_english_description_is_served_when_every_link_and_address_survives() -> None:
    source = "Notas: https://ejemplo.org/senderos y escribe a hola@ejemplo.org o @senderos."
    english = "Notes: https://ejemplo.org/senderos and write to hola@ejemplo.org or @senderos."
    _, attrs = with_english(_SOURCE, {"description": source}, {"description_en": english})
    assert attrs["description"] == english and attrs["description_original"] == source


def test_an_english_description_that_changed_a_link_is_not_served() -> None:
    source = "Más en https://ejemplo.org/senderos-largos."
    _, attrs = with_english(
        _SOURCE,
        {"description": source},
        {"description_en": "More at https://example.org/long-trails."},
    )
    assert attrs["description"] == source and "description_original" not in attrs


def test_applied_again_to_its_own_result_it_changes_nothing() -> None:
    """The rows migration may run over a row the import already made English."""
    once = with_english(*_row(), _TRANSLATION)
    twice = with_english(once[0], dict(once[1]), _TRANSLATION)
    assert twice == once


def test_an_english_title_the_same_as_the_source_keeps_no_original() -> None:
    title, attrs = with_english("Trails", {}, {"title_en": "Trails"})
    assert title == "Trails" and "title_original" not in attrs


def test_the_callers_type_attrs_are_not_changed() -> None:
    attrs: dict[str, Any] = {"description": "x"}
    with_english(_SOURCE, attrs, _TRANSLATION)
    assert attrs == {"description": "x"}
