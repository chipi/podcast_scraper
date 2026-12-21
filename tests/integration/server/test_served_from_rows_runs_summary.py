"""Served from rows with the corpus directory absent, /corpus/runs/summary is each run's
``ingestion_runs`` row, which the corpus import backfills from every ``run.json`` (operator route
3, database 2026-11-30).

Named, not hidden: under rows a run has no file, so ``relative_path`` is the run's natural id; its
``feed_id`` is its source's feed id (the catalog's), where files take the run directory's feed
folder. In the fixture the two are the same (``p01``); on prod they differ (a folder
``rss_<host>_<hash>`` against ``sha256:...``), and only the rows' matches ``/corpus/feeds``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete

from podcast_scraper.db.corpus_keys import source_natural_id
from podcast_scraper.db.ingestion_runs import import_runs
from podcast_scraper.db.schema import ingestion_runs
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from tests._database import worker_database_url
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

GIVEN = "run_6f1c0a2e_20261101-000000"
STAMPED = "run_20261102-000000"
#: A run that wrote no episode: no metadata of its own, its source is its feed folder's.
IDLE = "run_9b7d1e40_20261104-000000"


def _run(run_id: str, created_at: str, **metrics: Any) -> Dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "created_at": created_at,
        "metrics": {"run_duration_seconds": 12.5, "episodes_scraped_total": 2, **metrics},
    }


def _p01_metadata() -> Path:
    return next((APP_VALIDATION_CORPUS / "feeds" / "p01").glob("run_*/metadata/*.metadata.json"))


SOURCE = source_natural_id(json.loads(_p01_metadata().read_text("utf-8")))
NATURAL_IDS = [f"9b7d1e40:{SOURCE}", f"{STAMPED}:{SOURCE}", f"6f1c0a2e:{SOURCE}"]


def _corpus(root: Path) -> Path:
    meta = _p01_metadata()
    for name, body in (
        (GIVEN, _run("6f1c0a2e", "2026-11-01T00:10:00Z", errors_total=0)),
        (STAMPED, _run("2026-11-02T00:20:00Z", "2026-11-02T00:20:00Z", errors_total=3)),
    ):
        run = root / "feeds" / "p01" / name
        (run / "metadata").mkdir(parents=True)
        shutil.copy(meta, run / "metadata" / meta.name)
        (run / "run.json").write_text(json.dumps(body), "utf-8")
    idle = root / "feeds" / "p01" / IDLE
    idle.mkdir(parents=True)
    (idle / "run.json").write_text(
        json.dumps(_run("9b7d1e40", "2026-11-04T00:05:00Z", episodes_scraped_total=0)), "utf-8"
    )
    broken = root / "feeds" / "p01" / "run_20261103-000000"
    broken.mkdir(parents=True)
    (broken / "run.json").write_text("{not json", "utf-8")
    return root


@pytest.fixture
def runs_written(tmp_path: Path) -> Iterator[Path]:
    root = _corpus(tmp_path / "corpus")
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            written, skipped = import_runs(conn, root)
            assert written == 3
            assert [s[0] for s in skipped] == ["feeds/p01/run_20261103-000000/run.json"]
            assert import_runs(conn, root) == (0, skipped)
        yield root
    finally:
        with engine.begin() as conn:
            conn.execute(delete(ingestion_runs).where(ingestion_runs.c.natural_id.in_(NATURAL_IDS)))
        engine.dispose()


def test_a_run_colliding_with_another_runs_key_is_reported_not_dropped(tmp_path: Path) -> None:
    """Two run directories with one ``--run-id`` name one row: the second is listed in
    ``skipped`` with its key, never dropped silently; re-importing the same run is still silent
    (review of #2721, item 7)."""
    root = _corpus(tmp_path / "corpus")
    collider = root / "feeds" / "p01" / "run_6f1c0a2e_20261105-000000"
    collider.mkdir(parents=True)
    (collider / "run.json").write_text(
        json.dumps(_run("6f1c0a2e", "2026-11-05T00:10:00Z", errors_total=1)), "utf-8"
    )
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            written, skipped = import_runs(conn, root)
            assert written == 3
            reasons = dict(skipped)
            relpath = "feeds/p01/run_6f1c0a2e_20261105-000000/run.json"
            assert relpath in reasons, skipped
            assert f"6f1c0a2e:{SOURCE}" in reasons[relpath]
            assert import_runs(conn, root) == (0, skipped)
            conn.rollback()
    finally:
        engine.dispose()


def _runs(root: Path) -> list[Dict[str, Any]]:
    client = TestClient(create_app(root, static_dir=False), raise_server_exceptions=False)
    got = client.get("/api/corpus/runs/summary", params={"path": str(root)})
    assert got.status_code == 200, got.text
    runs: list[Dict[str, Any]] = got.json()["runs"]
    return runs


def test_the_runs_served_from_rows_are_the_files_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs_written: Path
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _runs(runs_written)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _runs(missing)
    assert not missing.exists()

    def _body(run: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in run.items() if k != "relative_path"}

    mine = [r for r in rows if r["run_id"] in ("9b7d1e40", "6f1c0a2e", "2026-11-02T00:20:00Z")]
    assert [_body(r) for r in mine] == [_body(f) for f in files]
    # The given --run-id keys its run; a run without one is keyed by its directory.
    assert [r["relative_path"] for r in mine] == NATURAL_IDS
    assert [f["feed_id"] for f in files] == ["p01", "p01", "p01"]
    assert [f["errors_total"] for f in files] == [None, 3, 0]


def _set_audience(source_natural: str, audience: str) -> None:
    from sqlalchemy import func, select, update

    from podcast_scraper.db.schema import content_items, corpus_revision, sources

    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            source_id = conn.execute(
                select(sources.c.source_id).where(sources.c.natural_id == source_natural)
            ).scalar_one()
            conn.execute(
                update(sources).where(sources.c.source_id == source_id).values(audience=audience)
            )
            conn.execute(
                update(content_items)
                .where(content_items.c.source_id == source_id)
                .values(audience=audience)
            )
            conn.execute(
                update(corpus_revision)
                .where(corpus_revision.c.id == 1)
                .values(revision=corpus_revision.c.revision + 1, updated_at=func.now())
            )
    finally:
        engine.dispose()


def test_a_review_shows_runs_are_the_admins_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs_written: Path
) -> None:
    """The route read every run with its source's feed id: a creator on the public operator
    surface saw a show in review's runs, feed id and counts (the fable advisor's router sweep,
    2026-12-14). Anyone but the admin reads only the runs of public shows."""
    from podcast_scraper import perf_cache
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    missing = tmp_path / "no-corpus-here"

    def run_ids(posture: str | None) -> set[str]:
        app = create_app(missing, static_dir=False)
        if posture is not None:
            app.state.serve_posture = posture
        with corpus_rows_settled(), perf_cache.fresh():
            got = TestClient(app).get("/api/corpus/runs/summary", params={"path": str(missing)})
        assert got.status_code == 200, got.text
        return {r["relative_path"] for r in got.json()["runs"]}

    assert set(NATURAL_IDS) <= run_ids("operator_public")
    _set_audience(SOURCE, "review")
    try:
        assert not set(NATURAL_IDS) & run_ids("operator_public")
        assert set(NATURAL_IDS) <= run_ids(None)
    finally:
        _set_audience(SOURCE, "public")
