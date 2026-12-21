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


@pytest.mark.parametrize("show", [True, False], ids=["translated", "untranslated"])
@pytest.mark.parametrize(
    ("route", "params", "key"),
    [
        ("/api/corpus/episodes", {}, "items"),
        ("/api/corpus/digest", {"window": "all", "include_topics": False}, "rows"),
    ],
    ids=["list", "digest"],
)
def test_the_list_and_digest_rows_carry_the_shows_originals(
    tmp_path: Path, route: str, params: dict, key: str, show: bool
) -> None:
    """#2776 step 3's rest: a row that serves the show's English name and description carries
    each original beside it, and none for a show served under its feed's own."""
    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app

    _corpus(tmp_path, show=show)
    res = TestClient(create_app(tmp_path, static_dir=False)).get(
        route, params={"path": str(tmp_path), **params}
    )
    assert res.status_code == 200, res.text
    [row] = res.json()[key]
    got = (
        row["feed_display_title"],
        row["feed_display_title_original"],
        row["feed_description"],
        row["feed_description_original"],
    )
    if show:
        assert got == ("Trail Sessions", _TITLE, _show()["description_en"], _DESCRIPTION)
    else:
        assert got == (_TITLE, None, _DESCRIPTION, None)


@pytest.mark.parametrize("show", [True, False], ids=["translated", "untranslated"])
def test_the_feeds_route_serves_the_shows_original_name(tmp_path: Path, show: bool) -> None:
    """#2776 step 7's rest: Studio's shows lists and the Show rail header read /api/corpus/feeds,
    whose response model dropped the ``title_original`` aggregate_feeds carries."""
    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app

    _corpus(tmp_path, show=show)
    body = (
        TestClient(create_app(tmp_path, static_dir=False))
        .get("/api/corpus/feeds", params={"path": str(tmp_path)})
        .json()
    )
    [feed] = body["feeds"]
    assert feed["title_original"] == (_TITLE if show else None)


@pytest.mark.parametrize("show", [True, False], ids=["translated", "untranslated"])
def test_the_feeds_route_serves_the_shows_original_description(tmp_path: Path, show: bool) -> None:
    """The Show rail shows the English show description; Studio's walk (S3, 2026-12-12) found no
    original beside it, as /api/corpus/feeds carried none to show."""
    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app

    _corpus(tmp_path, show=show)
    body = (
        TestClient(create_app(tmp_path, static_dir=False))
        .get("/api/corpus/feeds", params={"path": str(tmp_path)})
        .json()
    )
    [feed] = body["feeds"]
    assert feed["description"] == (_show()["description_en"] if show else _DESCRIPTION)
    assert feed["description_original"] == (_DESCRIPTION if show else None)
