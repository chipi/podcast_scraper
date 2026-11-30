"""Served from rows: the viewer graph's artifact listing and reads (``/api/artifacts``) with the
corpus directory absent.

The KG is rebuilt from rows (compared with its file in ``tests/integration/db/
test_artifacts_from_rows``). The listing names the same KG files as the files' listing; its size
and time are the rebuilt JSON's and the item row's, not a file's.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS  # noqa: E402
from podcast_scraper.server import catalog_cache  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from tests.integration.conftest import APP_VALIDATION_CORPUS  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _kg_listing(root: Path) -> list:
    r = TestClient(create_app(root, static_dir=False)).get(
        "/api/artifacts", params={"path": str(root)}
    )
    assert r.status_code == 200, r.text
    return [a for a in r.json()["artifacts"] if a["kind"] == "kg"]


def test_the_kg_listing_from_rows_names_the_files_listing_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _kg_listing(APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _kg_listing(missing)
    assert not missing.exists()
    assert len(files) == 55

    def named(items: list) -> list:
        return [(a["name"], a["relative_path"], a["kind"], a["publish_date"]) for a in items]

    assert named(rows) == named(files)
    assert all(a["size_bytes"] > 0 and a["mtime_utc"].endswith("Z") for a in rows)


def test_a_kg_is_read_from_rows_and_anything_else_is_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    row = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)[0]
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False))
    params = {"path": str(missing)}
    with corpus_rows_settled():
        kg = client.get(f"/api/artifacts/{row.kg_relative_path}", params=params)
        others = [
            client.get(f"/api/artifacts/{rel}", params=params).status_code
            for rel in (
                row.gi_relative_path,
                row.kg_relative_path.replace(row.kg_relative_path.rsplit("/", 1)[-1], "x.kg.json"),
                row.metadata_relative_path,
            )
        ]
    assert kg.status_code == 200, kg.text
    body = kg.json()
    assert body["schema_version"] == "3.0"
    assert body["nodes"][0]["id"] == f"episode:{row.episode_id}"
    assert others == [404, 404, 404]
