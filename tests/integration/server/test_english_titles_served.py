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


def test_the_episode_detail_route_serves_the_english_description_beside_the_source(
    tmp_path: Path,
) -> None:
    """Studio's episode details show the English description with the original under it (item
    10's Studio check, 2026-12-13: the route served only the original)."""
    import json
    import shutil

    from fastapi.testclient import TestClient

    from podcast_scraper.server.app import create_app

    if not _FIXTURE.is_dir():
        pytest.skip(f"fixture corpus missing: {_FIXTURE}")
    root = tmp_path / "corpus"
    shutil.copytree(_FIXTURE / "feeds" / "p10", root / "feeds" / "p10")
    ledger = next(root.glob("feeds/p10/run_*/transcripts/p10_e01.translation.json"))
    doc = json.loads(ledger.read_text(encoding="utf-8"))
    english = "Lucía Herrera talks with the trail builder Javier Benavides about drainage."
    doc["description_en"] = english
    ledger.write_text(json.dumps(doc), encoding="utf-8")
    meta = next(root.glob("feeds/p10/run_*/metadata/p10_e01.metadata.json"))
    detail = TestClient(create_app(root, static_dir=False)).get(
        "/api/corpus/episodes/detail",
        params={"path": str(root), "metadata_relpath": str(meta.relative_to(root))},
    )
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["episode_description"] == english
    assert body["episode_description_original"].startswith("Lucía Herrera conversa con")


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
