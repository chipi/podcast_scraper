"""Served from rows: the relational routes answer from the corpus graph rebuilt from rows, with the
corpus directory absent.

The graph itself is compared with the files' in ``tests/integration/db/test_artifacts_from_rows``.
Route by route there is nothing more to compare with public alone: the routes walk insights, and
the insight layer is an installed extension's read hook (``read_hooks.graph_artifacts``), so from
the files every route answers empty for every fixture subject (measured 2026-11-30). One answer
does differ: the fixture's KG files have no Source node, so a show's episodes are empty from the
files and listed from rows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS  # noqa: E402
from podcast_scraper.search.corpus_graph import clear_corpus_graph_cache  # noqa: E402
from podcast_scraper.server import catalog_cache  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from tests.integration.conftest import APP_VALIDATION_CORPUS  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _answers(root: Path, asks: List[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
    client = TestClient(create_app(root, static_dir=False))
    out = []
    for route, param, value in asks:
        r = client.get(f"/api/relational/{route}", params={param: value, "path": str(root)})
        assert r.status_code == 200, (route, value, r.text)
        out.append(r.json())
    return out


def test_a_shows_episodes_come_from_the_source_node_only_rows_have(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    row = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)[0]
    podcast = f"podcast:{row.feed_id}"
    same_show = {
        f"episode:{r.episode_id}"
        for r in catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
        if r.feed_id == row.feed_id
    }
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    clear_corpus_graph_cache()
    (from_files,) = _answers(APP_VALIDATION_CORPUS, [("episodes", "podcast", podcast)])
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    clear_corpus_graph_cache()
    with corpus_rows_settled():
        (from_rows,) = _answers(missing, [("episodes", "podcast", podcast)])
    clear_corpus_graph_cache()
    assert from_files["results"] == []
    assert {n["id"] for n in from_rows["results"]} == same_show
