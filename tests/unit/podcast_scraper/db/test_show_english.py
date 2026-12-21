"""A show's English name, description and category on its source row, the original beside each
(#2776, the operator 2026-12-10: show names are translated too). The English comes from the feed's
``show.translation.json`` (ingestion's contract v1, ENGLISH-ON-EVERY-SURFACE.md §3a), used only
when it is text, differs from the source and its source hash is the source's."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from podcast_scraper.db.corpus_rows import source_row
from podcast_scraper.translation.english import show_translation, with_show_english
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode

_TITLE = "Sesiones de Sendero"
_DESCRIPTION = "Charlas sobre senderos. Más en https://ejemplo.org y @senderos."
_CATEGORY = "Deportes"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _show(**over: Any) -> dict[str, Any]:
    show: dict[str, Any] = {
        "version": "1.0",
        "source_language": "es",
        "title_en": "Trail Sessions",
        "title_source_sha256": _sha(_TITLE),
        "description_en": "Talks about trails. More at https://ejemplo.org and @senderos.",
        "description_source_sha256": _sha(_DESCRIPTION),
        "category_en": "Sports",
        "category_source_sha256": _sha(_CATEGORY),
        "category_how": "apple",
    }
    show.update(over)
    return show


def _apply(
    show: Optional[dict[str, Any]],
) -> tuple[Optional[str], Optional[str], dict[str, Any]]:
    return with_show_english(_TITLE, _CATEGORY, {"feed_description": _DESCRIPTION}, show)


def test_the_english_name_description_and_category_are_served_the_source_kept_beside() -> None:
    title, category, attrs = _apply(_show())
    assert (title, category) == ("Trail Sessions", "Sports")
    assert attrs["feed_description"].startswith("Talks about trails.")
    assert attrs["title_original"] == _TITLE
    assert attrs["feed_description_original"] == _DESCRIPTION
    assert attrs["category_original"] == _CATEGORY


def test_no_show_file_leaves_the_source() -> None:
    assert _apply(None) == (_TITLE, _CATEGORY, {"feed_description": _DESCRIPTION})


def test_a_stale_hash_serves_the_source_and_keeps_no_original() -> None:
    """The feed changed its text since the run wrote the file: never pair the English of an old
    name with the new one."""
    title, _, attrs = _apply(_show(title_source_sha256=_sha("An older name")))
    assert title == _TITLE and "title_original" not in attrs


def test_an_english_text_with_no_hash_is_not_served() -> None:
    title, _, attrs = _apply(_show(title_source_sha256=None))
    assert title == _TITLE and "title_original" not in attrs


def test_a_null_empty_or_unchanged_english_serves_the_source() -> None:
    for english in (None, "", "  ", _TITLE):
        title, _, attrs = _apply(_show(title_en=english))
        assert title == _TITLE and "title_original" not in attrs, english


def test_a_description_that_lost_a_link_is_not_served() -> None:
    _, _, attrs = _apply(_show(description_en="Talks about trails. More at example.org."))
    assert attrs["feed_description"] == _DESCRIPTION
    assert "feed_description_original" not in attrs


def test_each_field_stands_alone() -> None:
    title, category, attrs = _apply(_show(category_en=None))
    assert (title, category) == ("Trail Sessions", _CATEGORY)
    assert "category_original" not in attrs


def test_applied_again_to_its_own_result_it_changes_nothing() -> None:
    once = _apply(_show())
    assert with_show_english(once[0], once[1], once[2], _show()) == once


def test_the_source_row_of_an_episode_carries_the_shows_english(tmp_path: Path) -> None:
    doc = _episode()
    doc["feed"].update(title=_TITLE, description=_DESCRIPTION, category=_CATEGORY, language="es")
    row = source_row(doc, show=_show())
    assert (row["title"], row["category"]) == ("Trail Sessions", "Sports")
    assert row["type_attrs"]["title_original"] == _TITLE
    assert row["type_attrs"]["category_original"] == _CATEGORY
    plain = source_row(doc)
    assert plain["title"] == _TITLE and "title_original" not in plain["type_attrs"]


def test_the_show_file_is_read_beside_the_feeds_runs(tmp_path: Path) -> None:
    feed = tmp_path / "feeds" / "rss_es"
    run = feed / "run_20261211-000000"
    (run / "metadata").mkdir(parents=True)
    assert show_translation(run / "metadata" / "e.metadata.json") is None
    (feed / "show.translation.json").write_text(json.dumps(_show()), encoding="utf-8")
    assert show_translation(run / "metadata" / "e.metadata.json") == _show()
    assert show_translation(tmp_path / "metadata" / "e.metadata.json") is None
