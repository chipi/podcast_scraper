"""POST /api/index/rebuild (GitHub #507 follow-up; batch 5 P1).

The route queues an index job (``corpus_reindex``) instead of building in a thread of the api, so
the build runs as its own process when the jobs queue reaches it. A second identical request
returns the queued job (it was a 409 while a thread ran), and ``GET /api/index/stats`` reads
progress and the last error from the job's row.

Requires ``fastapi`` and LanceDB (``pip install -e '.[dev,search]'``).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import patch

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("lancedb")

from fastapi.testclient import TestClient

from podcast_scraper.server import jobs
from podcast_scraper.server.app import create_app
from podcast_scraper.server.pipeline_job_registry import read_jobs

pytestmark = [pytest.mark.integration]


@pytest.fixture(autouse=True)
def _no_corpus_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """``GET /api/index/stats`` reads the corpus side of its staleness from rows
    (``intents.index_source_state``, plan row 22 search M5): no served item here. Without this the
    read needed a corpus engine some earlier test had configured, and alone it raised
    DatabaseNotConfigured."""
    from podcast_scraper.server import index_staleness

    state = {"newest": None, "has_items": False, "batch_ok": None}
    monkeypatch.setattr(index_staleness, "_source_state", lambda: state)


def test_index_rebuild_requires_corpus_path(tmp_path: Path) -> None:
    app = create_app(None, static_dir=False)
    client = TestClient(app)
    response = client.post("/api/index/rebuild")
    assert response.status_code == 400


def _corpus(tmp_path: Path) -> Path:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "a.metadata.json").write_text(
        '{"episode": {"episode_id": "e1"}, "feed": {}}',
        encoding="utf-8",
    )
    return tmp_path


@pytest.fixture
def drains(monkeypatch: pytest.MonkeyPatch) -> List[Path]:
    """The drain the route asks for after queueing; recorded, not run (no child is spawned)."""
    from podcast_scraper.server import index_rebuild

    seen: List[Path] = []

    async def drain(_app: Any, root: Path) -> None:
        seen.append(root)

    monkeypatch.setattr(index_rebuild, "_drain_unless_paused", drain)
    return seen


def _client(corpus: Path) -> TestClient:
    return TestClient(create_app(corpus, static_dir=False, enable_jobs_api=True))


def test_a_rebuild_is_queued_as_an_index_job_and_nothing_builds_in_the_api(
    tmp_path: Path, drains: List[Path]
) -> None:
    corpus = _corpus(tmp_path)
    with patch(
        "podcast_scraper.search.indexer.index_corpus",
        side_effect=AssertionError("the api must not build the index"),
    ):
        response = _client(corpus).post(
            "/api/index/rebuild", params={"path": str(corpus), "rebuild": "true"}
        )
    assert response.status_code == 202, response.text
    body = response.json()
    assert (body["accepted"], body["rebuild"], body["status"]) == (True, True, "queued")
    assert Path(body["corpus_path"]).resolve() == corpus.resolve()
    [job] = read_jobs(corpus)
    assert (job["job_id"], job["command_type"]) == (body["job_id"], "corpus_reindex")
    assert "--rebuild" in str(job["argv_summary"])
    assert drains == [corpus.resolve()]


def test_a_second_identical_request_returns_the_queued_job(
    tmp_path: Path, drains: List[Path]
) -> None:
    corpus = _corpus(tmp_path)
    client = _client(corpus)
    first = client.post("/api/index/rebuild", params={"path": str(corpus)})
    second = client.post("/api/index/rebuild", params={"path": str(corpus)})
    assert (first.status_code, second.status_code) == (202, 202)
    assert first.json()["job_id"] == second.json()["job_id"]
    assert len(read_jobs(corpus)) == 1


@pytest.mark.parametrize(
    "override",
    [
        {"embedding_model": "m"},
        {"vector_index_path": "elsewhere"},
        {"vector_index_types": "insight"},
    ],
)
def test_a_retired_build_override_is_refused(
    tmp_path: Path, drains: List[Path], override: dict
) -> None:
    corpus = _corpus(tmp_path)
    response = _client(corpus).post("/api/index/rebuild", params={"path": str(corpus), **override})
    assert response.status_code == 400
    assert next(iter(override)) in response.json()["detail"]
    assert read_jobs(corpus) == []


def test_without_a_jobs_queue_nothing_is_queued(tmp_path: Path, drains: List[Path]) -> None:
    corpus = _corpus(tmp_path)
    client = TestClient(create_app(corpus, static_dir=False))
    response = client.post("/api/index/rebuild", params={"path": str(corpus)})
    assert response.status_code == 503
    assert read_jobs(corpus) == []


def _set_status(corpus: Path, job_id: str, status: str, reason: Any = None) -> None:
    def fn(rows: List[dict]) -> None:
        for j in rows:
            if j["job_id"] == job_id:
                j["status"], j["error_reason"] = status, reason

    jobs.with_jobs_locked_mutate(corpus, fn)


def test_stats_read_the_index_job_row(tmp_path: Path, drains: List[Path]) -> None:
    corpus = _corpus(tmp_path)
    client = _client(corpus)
    job_id = client.post("/api/index/rebuild", params={"path": str(corpus)}).json()["job_id"]

    def stats() -> Any:
        return client.get("/api/index/stats", params={"path": str(corpus)}).json()

    queued = stats()
    assert (queued["rebuild_in_progress"], queued["rebuild_queued"]) == (True, True)
    _set_status(corpus, job_id, jobs.STATUS_RUNNING)
    running = stats()
    assert (running["rebuild_in_progress"], running["rebuild_queued"]) == (True, False)
    _set_status(corpus, job_id, jobs.STATUS_FAILED, "exit_code_6")
    failed = stats()
    assert (failed["rebuild_in_progress"], failed["rebuild_last_error"]) == (False, "exit_code_6")


def test_the_themes_route_waits_for_a_queued_index_job(
    tmp_path: Path, drains: List[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.search import groupings
    from podcast_scraper.server.routes.app_auth import require_viewer_access

    monkeypatch.setattr(groupings, "available", lambda: True)
    corpus = _corpus(tmp_path)
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    app.dependency_overrides[require_viewer_access] = lambda: None
    client = TestClient(app)
    job_id = client.post("/api/index/rebuild", params={"path": str(corpus)}).json()["job_id"]
    response = client.post("/api/corpus/topic-clusters/rebuild", params={"path": str(corpus)})
    assert response.status_code == 409
    assert job_id in response.json()["detail"]


def test_the_themes_route_waits_for_a_running_pipeline_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A nightly is a pipeline job, not an index job, and it re-derives the themes after its
    index: a themes rebuild in the api beside it would write the same topic_clusters.json."""
    from podcast_scraper.search import groupings
    from podcast_scraper.server.routes.app_auth import require_viewer_access

    monkeypatch.setattr(groupings, "available", lambda: True)
    corpus = _corpus(tmp_path)

    def add(rows: List[dict]) -> None:
        rows.append(
            jobs._new_job_record(
                job_id="nightly-1",
                argv=["python", "-m", "podcast_scraper.cli"],
                log_relpath=".viewer/jobs/nightly-1.log",
                status=jobs.STATUS_RUNNING,
            )
        )

    jobs.with_jobs_locked_mutate(corpus, add)
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    app.dependency_overrides[require_viewer_access] = lambda: None
    response = TestClient(app).post(
        "/api/corpus/topic-clusters/rebuild", params={"path": str(corpus)}
    )
    assert response.status_code == 409
    assert "nightly-1" in response.json()["detail"]


def test_the_drain_after_queueing_skips_an_api_that_cannot_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.server import index_rebuild, queue_sweeper

    ran: List[str] = []

    async def drain(_app: Any, _root: Path) -> None:
        ran.append("drain")

    monkeypatch.setattr(jobs, "drain_queue_async", drain)
    monkeypatch.delenv("PODCAST_PIPELINE_EXEC_MODE", raising=False)
    app: Any = SimpleNamespace(state=SimpleNamespace())
    asyncio.run(index_rebuild._drain_unless_paused(app, tmp_path))
    assert ran == []
    app.state.jobs_subprocess_factory = object()
    asyncio.run(index_rebuild._drain_unless_paused(app, tmp_path))
    assert ran == ["drain"]
    queue_sweeper.pause_drain(tmp_path)
    asyncio.run(index_rebuild._drain_unless_paused(app, tmp_path))
    assert ran == ["drain"]
