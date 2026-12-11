"""A show's English name, description and category on every way it is served, the original beside
each (#2776): the rows import and the files catalog read the same ``show.translation.json``, so the
catalog from rows and the files catalog agree."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import sources
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.catalog_rows import catalog_from_rows
from podcast_scraper.server.corpus_catalog import build_catalog_rows
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_show_english import (
    _CATEGORY,
    _DESCRIPTION,
    _show,
    _TITLE,
)
from tests.unit.podcast_scraper.search.test_rows_source import (
    _full_doc,
    _REGISTRY,
    _transcript,
    _write,
)

pytestmark = [pytest.mark.integration]

_SHOW_FIELDS = (
    "feed_title",
    "feed_title_original",
    "feed_description",
    "feed_description_original",
    "feed_category",
    "feed_category_original",
)


def _corpus(root: Path, *, show: bool = True) -> None:
    doc = _full_doc(language="es")
    doc["feed"].update(title=_TITLE, description=_DESCRIPTION, category=_CATEGORY, language="es")
    _write(root, "0001 - One", doc, body=_transcript())
    if show:
        (root / "feeds" / "rss_example" / "show.translation.json").write_text(
            json.dumps(_show()), encoding="utf-8"
        )


def _fields(row: object) -> dict[str, object]:
    return {name: getattr(row, name) for name in _SHOW_FIELDS}


def test_the_imported_source_row_is_the_shows_english_with_its_originals(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    title, category, attrs = conn.execute(
        select(sources.c.title, sources.c.category, sources.c.type_attrs)
    ).one()
    assert (title, category) == ("Trail Sessions", "Sports")
    assert attrs["feed_description"].startswith("Talks about trails.")
    assert (attrs["title_original"], attrs["category_original"]) == (_TITLE, _CATEGORY)
    assert attrs["feed_description_original"] == _DESCRIPTION
    conn.rollback()


def test_the_catalog_from_rows_and_the_files_catalog_serve_the_same_english(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    [from_rows] = catalog_from_rows(conn, viewer=Viewer.ADMIN)
    [from_files] = build_catalog_rows(tmp_path)
    assert (
        _fields(from_rows)
        == _fields(from_files)
        == {
            "feed_title": "Trail Sessions",
            "feed_title_original": _TITLE,
            "feed_description": _show()["description_en"],
            "feed_description_original": _DESCRIPTION,
            "feed_category": "Sports",
            "feed_category_original": _CATEGORY,
        }
    )
    conn.rollback()


def test_with_no_show_file_both_serve_the_source_and_no_original(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path, show=False)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    [from_rows] = catalog_from_rows(conn, viewer=Viewer.ADMIN)
    [from_files] = build_catalog_rows(tmp_path)
    assert (
        _fields(from_rows)
        == _fields(from_files)
        == {
            "feed_title": _TITLE,
            "feed_title_original": None,
            "feed_description": _DESCRIPTION,
            "feed_description_original": None,
            "feed_category": _CATEGORY,
            "feed_category_original": None,
        }
    )
    conn.rollback()


def test_the_shows_list_carries_the_original_name_so_a_listener_finds_it_by_either(
    tmp_path: Path,
) -> None:
    from podcast_scraper.server.corpus_catalog import aggregate_feeds

    _corpus(tmp_path)
    [feed] = aggregate_feeds(build_catalog_rows(tmp_path))
    assert (feed["display_title"], feed["title_original"]) == ("Trail Sessions", _TITLE)


def test_an_untranslated_show_has_no_original_name(tmp_path: Path) -> None:
    from podcast_scraper.server.corpus_catalog import aggregate_feeds

    _corpus(tmp_path, show=False)
    [feed] = aggregate_feeds(build_catalog_rows(tmp_path))
    assert (feed["display_title"], feed["title_original"]) == (_TITLE, None)


def test_the_episode_detail_route_serves_the_shows_originals(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app

    _corpus(tmp_path)
    [row] = build_catalog_rows(tmp_path)
    body = (
        TestClient(create_app(tmp_path, static_dir=False))
        .get(
            "/api/corpus/episodes/detail",
            params={"path": str(tmp_path), "metadata_relpath": row.metadata_relative_path},
        )
        .json()
    )
    assert body["feed_description"] == _show()["description_en"]
    assert (body["podcast_title_original"], body["podcast_description_original"]) == (
        _TITLE,
        _DESCRIPTION,
    )
