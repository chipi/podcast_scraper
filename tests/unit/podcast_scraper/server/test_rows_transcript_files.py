"""Served from rows, a transcript path's stem and variant (``server.rows_transcript_files``): a stem
that itself ends in what reads as a language is the stem when it names an item (review item 9)."""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import rows_transcript_files as rtf

RUN = "feeds/rss_x_1/run_1"


def _items(monkeypatch: pytest.MonkeyPatch, *stems: str) -> None:
    ids = {f"{RUN}/metadata/{s}.metadata.json": i for i, s in enumerate(stems, start=1)}
    monkeypatch.setattr(rtf, "_item_id", lambda _root, relpath, **_k: ids.get(relpath))


def test_a_stem_ending_in_a_tld_is_the_stem_when_it_names_an_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _items(monkeypatch, "0003 - Meet x.ai")
    assert rtf._resolve(Path("/r"), RUN, "0003 - Meet x.ai", viewer=Viewer.ADMIN) == (
        1,
        ("en", "raw"),
    )


def test_an_own_language_body_is_read_when_the_whole_name_names_no_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _items(monkeypatch, "0003 - Hola")
    assert rtf._resolve(Path("/r"), RUN, "0003 - Hola.es", viewer=Viewer.ADMIN) == (1, ("raw",))
    assert rtf._resolve(Path("/r"), RUN, "0003 - Hola", viewer=Viewer.ADMIN) == (1, ("en", "raw"))


def test_both_readings_naming_items_take_the_whole_name_as_the_files_do(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``<stem>.ai.txt`` is the file of the item whose stem is ``<stem>.ai``."""
    _items(monkeypatch, "0003 - Meet x", "0003 - Meet x.ai")
    assert rtf._resolve(Path("/r"), RUN, "0003 - Meet x.ai", viewer=Viewer.ADMIN) == (
        2,
        ("en", "raw"),
    )


def test_a_variant_suffix_and_an_unknown_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _items(monkeypatch, "0003 - Meet x.ai")
    assert rtf._resolve(Path("/r"), RUN, "0003 - Meet x.ai.adfree", viewer=Viewer.ADMIN) == (
        1,
        ("adfree",),
    )
    assert rtf._resolve(Path("/r"), RUN, "0004 - Nobody", viewer=Viewer.ADMIN) is None
