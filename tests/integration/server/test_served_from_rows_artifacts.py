"""Served from rows: the viewer graph's artifact listing and reads (``/api/artifacts``) with the
corpus directory absent.

The KG and GI are rebuilt from rows (compared with their files in ``tests/integration/db/
test_artifacts_from_rows``), the bridge is its sidecar row. The listing names the same files as the
files' listing, of every installed kind, from the catalog with nothing built: its size is 0 and its
time the item row's, not a file's.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS  # noqa: E402
from podcast_scraper.server import catalog_cache  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from tests.integration.conftest import APP_VALIDATION_CORPUS  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _listing(root: Path) -> list:
    r = TestClient(create_app(root, static_dir=False)).get(
        "/api/artifacts", params={"path": str(root)}
    )
    assert r.status_code == 200, r.text
    artifacts: list = r.json()["artifacts"]
    return artifacts


def _kg_listing(root: Path) -> list:
    return [a for a in _listing(root) if a["kind"] == "kg"]


#: The kinds the insight stage installs (Common's ``stage_hooks``); public's tests have no stage.
_INSIGHT_KINDS = [("gi", ".gi.json"), ("bridge", ".bridge.json")]


def test_the_kg_listing_from_rows_names_the_files_listing_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _kg_listing(APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _kg_listing(missing)
    assert not missing.exists()
    assert len(files) == 55

    def named(items: list) -> list:
        return [(a["name"], a["relative_path"], a["kind"], a["publish_date"]) for a in items]

    assert named(rows) == named(files)
    assert all(a["size_bytes"] == 0 and a["mtime_utc"].endswith("Z") for a in rows)


def test_with_the_insight_stage_the_listing_from_rows_names_every_kind_and_builds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Census of the graph views (2026-12-02): the listing built every KG to measure its JSON, 2.1 s
    for 3,610 items on the prod snapshot, and listed no GI or bridge. It is the catalog's now."""
    from podcast_scraper import perf_cache, stage_hooks
    from podcast_scraper.db import artifacts_from_rows
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    monkeypatch.setattr(stage_hooks, "artifact_kinds", lambda: _INSIGHT_KINDS)
    # The listing is cached per corpus, and a process's installed kinds never change but here.
    perf_cache.clear("artifact_listing")
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _listing(APP_VALIDATION_CORPUS)
    perf_cache.clear("artifact_listing")
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)

    def built(*_a: object, **_k: object) -> None:
        raise AssertionError("the listing built an artifact")

    for name in ("kg_artifacts_from_rows", "gi_artifacts_from_rows", "kg_from_rows"):
        monkeypatch.setattr(artifacts_from_rows, name, built)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _listing(missing)

    def named(items: list) -> list:
        return [(a["name"], a["relative_path"], a["kind"], a["publish_date"]) for a in items]

    assert {a["kind"] for a in files} == {"kg", "gi", "bridge"}
    assert named(rows) == named(files)


def test_a_gi_and_a_bridge_are_read_from_rows_with_the_insight_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Studio's insight layer loads an episode's ``.gi.json`` and ``.bridge.json`` here: the GI as
    ``gi_from_rows`` builds it, the bridge as its file is (its sidecar row)."""
    import json

    from podcast_scraper import stage_hooks
    from podcast_scraper.db.artifacts_from_rows import gi_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from tests._corpus_rows import corpus_rows_settled

    row = next(
        r
        for r in catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
        if r.has_gi and r.has_bridge
    )
    bridge_file = json.loads((APP_VALIDATION_CORPUS / row.bridge_relative_path).read_text())
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setattr(stage_hooks, "artifact_kinds", lambda: _INSIGHT_KINDS)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False))
    params = {"path": str(missing)}
    with corpus_rows_settled():
        item_id = next(
            r.item_id
            for r in catalog_cache.cached_catalog(missing, viewer=Viewer.ADMIN)
            if r.metadata_relative_path == row.metadata_relative_path
        )
        gi = client.get(f"/api/artifacts/{row.gi_relative_path}", params=params)
        bridge = client.get(f"/api/artifacts/{row.bridge_relative_path}", params=params)
        assert item_id is not None
        with read_connection(corpus_ro_engine()) as conn:
            want_gi = gi_from_rows(conn, item_id, viewer=Viewer.ADMIN)
    assert gi.status_code == 200, gi.text
    assert gi.json() == json.loads(json.dumps(want_gi, default=str))
    assert gi.json()["nodes"]
    assert bridge.status_code == 200, bridge.text
    assert bridge.json() == bridge_file


def test_a_kg_is_read_from_rows_and_anything_else_is_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    row = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)[0]
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    client = TestClient(create_app(missing, static_dir=False))
    params = {"path": str(missing)}
    from podcast_scraper.search.corpus_scope import episode_artifact_kinds

    with corpus_rows_settled():
        kg = client.get(f"/api/artifacts/{row.kg_relative_path}", params=params)
        gi = client.get(f"/api/artifacts/{row.gi_relative_path}", params=params)
        others = [
            client.get(f"/api/artifacts/{rel}", params=params).status_code
            for rel in (
                row.kg_relative_path.replace(row.kg_relative_path.rsplit("/", 1)[-1], "x.kg.json"),
                row.metadata_relative_path,
            )
        ]
    assert kg.status_code == 200, kg.text
    body = kg.json()
    assert body["schema_version"] == "3.0"
    assert body["nodes"][0]["id"] == f"episode:{row.episode_id}"
    # The GI is served only with an installed stage that has the kind (Common's insight stage),
    # and then rebuilt from rows: the corpus directory does not exist.
    if "gi" in {kind for kind, _suffix in episode_artifact_kinds()}:
        assert gi.status_code == 200, gi.text
        assert (gi.json()["schema_version"], gi.json()["item_id"]) == ("4.0", row.episode_id)
    else:
        assert gi.status_code == 404
    assert others == [404, 404]
