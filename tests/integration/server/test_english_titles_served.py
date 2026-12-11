"""A non-English episode's English title on every surface, its source title beside it (#2776): the
app is English, the transcript the only place a listener chooses a language (the operator,
2026-12-10). The committed corpus's Spanish and Italian shows carry ``title_en`` in their
``.translation.json``."""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

pytestmark = [pytest.mark.integration]

_FIXTURE = Path("tests/fixtures/app-validation-corpus/v3")


def _row(relpath_end: str):
    from podcast_scraper.server.catalog_cache import cached_catalog

    if not _FIXTURE.is_dir():
        pytest.skip(f"fixture corpus missing: {_FIXTURE}")
    rows = [
        r
        for r in cached_catalog(_FIXTURE.resolve(), viewer=Viewer.ADMIN)
        if r.metadata_relative_path.endswith(relpath_end)
    ]
    assert len(rows) == 1, relpath_end
    return rows[0]


def test_a_spanish_episode_is_served_under_its_english_title() -> None:
    row = _row("p10_e01.metadata.json")
    assert row.episode_title == "Building Trails That Last"
    assert row.episode_language == "es"


def test_a_spanish_episode_keeps_its_source_title_beside_the_english() -> None:
    """Studio shows the original beside the English (the operator, 2026-12-10); the fixture's
    translation has no ``description_en``, so its description is the source's and has none."""
    row = _row("p10_e01.metadata.json")
    assert row.episode_title_original == "Construyendo Senderos Que Duran"
    assert row.episode_description_original is None


def test_an_english_episode_keeps_its_title() -> None:
    row = _row("p01_e01.metadata.json")
    assert row.episode_title and row.episode_language == "en"
    assert (row.episode_title_original, row.episode_description_original) == (None, None)


def test_the_episode_detail_route_serves_the_source_title_beside_the_english() -> None:
    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app

    row = _row("p10_e01.metadata.json")
    root = _FIXTURE.resolve()
    detail = TestClient(create_app(root, static_dir=False)).get(
        "/api/corpus/episodes/detail",
        params={"path": str(root), "metadata_relpath": row.metadata_relative_path},
    )
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert (body["episode_title"], body["episode_title_original"]) == (
        "Building Trails That Last",
        "Construyendo Senderos Que Duran",
    )
    assert body["episode_description_original"] is None


@pytest.mark.parametrize(
    ("route", "params", "key"),
    [
        ("/api/corpus/episodes", {"limit": 200}, "items"),
        ("/api/corpus/digest", {"window": "all", "include_topics": False, "max_rows": 200}, "rows"),
    ],
    ids=["list", "digest"],
)
def test_the_list_and_digest_rows_carry_the_source_title_beside_the_english(
    route: str, params: dict, key: str
) -> None:
    """#2776 step 3's rest: every route that serves an episode's title carries its original."""
    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app
    from podcast_scraper.server.catalog_cache import cached_catalog

    _row("p10_e01.metadata.json")
    root = _FIXTURE.resolve()
    catalog = {
        r.metadata_relative_path: r.episode_title_original
        for r in cached_catalog(root, viewer=Viewer.ADMIN)
    }
    client = TestClient(create_app(root, static_dir=False))
    res = client.get(route, params={"path": str(root), **params})
    assert res.status_code == 200, res.text
    rows = res.json()[key]
    served = {r["metadata_relative_path"]: r["episode_title_original"] for r in rows}
    assert served == {path: catalog[path] for path in served}
    assert any(original for original in served.values()), "no translated episode served"
    assert any(original is None for original in served.values()), "no English episode served"
