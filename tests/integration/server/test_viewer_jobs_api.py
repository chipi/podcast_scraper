"""Integration tests for opt-in /api/jobs pipeline API (Phase 2)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("fastapi")

from podcast_scraper.server.app import create_app
from podcast_scraper.server.pipeline_job_registry import with_jobs_locked_mutate
from podcast_scraper.server.routes import jobs as jobs_mod

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "ep1.gi.json").write_text(
        json.dumps({"grounded_insights": {"version": "1.0"}}), encoding="utf-8"
    )
    return tmp_path


class _FakeProcImmediate:
    """Subprocess stand-in that finishes immediately (TestClient runs response backgrounds)."""

    pid = 91002

    async def wait(self) -> int:
        return 0


@pytest.fixture()
def fake_factory_immediate() -> object:
    async def _factory(argv: list[str], corpus_root: Path, log_abs: Path):  # noqa: ARG001
        log_abs.parent.mkdir(parents=True, exist_ok=True)
        log_abs.write_bytes(b"fake-log\n")
        return _FakeProcImmediate()

    return _factory


def test_jobs_list_requires_corpus_when_server_has_no_default_output_dir() -> None:
    app = FastAPI()
    app.state.output_dir = None
    app.state.jobs_api_enabled = True
    app.include_router(jobs_mod.router, prefix="/api")
    client = TestClient(app)
    r = client.get("/api/jobs")
    assert r.status_code == 400
    assert "Corpus path" in r.json().get("detail", "")


def test_jobs_rejects_corpus_path_outside_anchor_via_shared_exception_handler(
    corpus: Path,
) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    r = client.get("/api/jobs", params={"path": "/etc"})
    assert r.status_code == 400
    assert "subdirectory" in r.json().get("detail", "").lower()


def test_jobs_api_disabled_returns_500_when_router_mounted_without_create_app_guard(
    tmp_path: Path,
) -> None:
    """``_corpus_and_operator`` rejects calls when ``jobs_api_enabled`` is false (misconfiguration)."""
    app = FastAPI()
    app.state.output_dir = tmp_path
    app.state.jobs_api_enabled = False
    app.include_router(jobs_mod.router, prefix="/api")
    client = TestClient(app)
    r = client.get("/api/jobs", params={"path": str(tmp_path)})
    assert r.status_code == 500
    assert "jobs_api" in r.json().get("detail", "").lower()


def test_jobs_not_mounted_by_default(corpus: Path) -> None:
    app = create_app(corpus, static_dir=False)
    client = TestClient(app)
    assert client.get("/api/health").json().get("jobs_api") is False
    assert client.post("/api/jobs", params={"path": str(corpus)}).status_code == 404


def test_jobs_only_uses_per_corpus_operator_path(corpus: Path) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    assert getattr(app.state, "operator_config_fixed_path", None) is None


_TERMINAL_STATUSES = {"succeeded", "failed", "cancelled", "stale"}


def _await_terminal(
    client: TestClient, corpus: Path, job_id: str, *, timeout_s: float = 10.0
) -> dict:
    """Poll a job until it reaches a terminal state, and return the final record.

    Fails loudly with the last-seen status rather than returning a non-terminal row, so a
    monitor task that never runs shows up as a real failure instead of a confusing
    ``'running' != 'succeeded'``.
    """
    deadline = time.monotonic() + timeout_s
    row: dict = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}", params={"path": str(corpus)})
        assert resp.status_code == 200
        row = resp.json()
        if row.get("status") in _TERMINAL_STATUSES:
            return row
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never reached a terminal state; last={row}")


def test_jobs_health_and_submit_completes(corpus: Path, fake_factory_immediate: object) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    app.state.jobs_subprocess_factory = fake_factory_immediate

    # ``with`` is load-bearing here, not style. Since #1653 the child is awaited in a
    # background task rather than inline in the request path (awaiting it inline made
    # ``drain_queue_async`` block for the promoted job's whole lifetime, which would stall the
    # queue sweeper's startup sweep inside the FastAPI lifespan). A bare ``TestClient`` spins
    # up and tears down a portal *per request*, so a task outliving its request has no loop
    # left to finish on — an artifact of the test transport, not of the server, which runs one
    # long-lived loop. The context manager keeps a single portal for the client's lifetime.
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json().get("jobs_api") is True

        r = client.post("/api/jobs", params={"path": str(corpus)})
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        lst = client.get("/api/jobs", params={"path": str(corpus)})
        assert lst.status_code == 200
        rows = lst.json()["jobs"]
        assert any(j["job_id"] == job_id for j in rows)

        # Still reaches ``succeeded``; it just no longer does so *before this line runs*.
        one = _await_terminal(client, corpus, job_id)
        assert one.get("status") == "succeeded", one

        log_r = client.get(f"/api/jobs/{job_id}/log", params={"path": str(corpus)})
        assert log_r.status_code == 200
        assert log_r.text.strip() == "fake-log"

        log_q = client.get(
            "/api/jobs/subprocess-log", params={"path": str(corpus), "job_id": job_id}
        )
        assert log_q.status_code == 200
        assert log_q.text.strip() == "fake-log"

        tail = client.get(
            f"/api/jobs/{job_id}/log-tail", params={"path": str(corpus), "max_bytes": 4096}
        )
        assert tail.status_code == 200
        body = tail.json()
        assert body.get("truncated") is False
        assert "fake-log" in body.get("text", "")

        tail_q = client.get(
            "/api/jobs/subprocess-log-tail",
            params={"path": str(corpus), "job_id": job_id, "max_bytes": 4096},
        )
        assert tail_q.status_code == 200
        body_q = tail_q.json()
        assert body_q.get("truncated") is False
        assert "fake-log" in body_q.get("text", "")


def test_jobs_reconcile_marks_dead_pid(corpus: Path) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)

    def seed(jobs: list) -> None:
        jobs.append(
            {
                "job_id": "dead-pid-job",
                "command_type": "full_incremental_pipeline",
                "status": "running",
                "created_at": "2020-01-01T00:00:00Z",
                "started_at": "2020-01-01T00:00:01Z",
                "ended_at": None,
                "pid": 9_876_543,
                "argv_summary": "[]",
                "exit_code": None,
                "log_relpath": ".viewer/jobs/dead-pid-job.log",
                "error_reason": None,
                "cancel_requested": False,
            }
        )

    with_jobs_locked_mutate(corpus, seed)
    rec = client.post("/api/jobs/reconcile", params={"path": str(corpus)})
    assert rec.status_code == 200
    body = rec.json()
    assert body["updated"] >= 1
    row = client.get("/api/jobs/dead-pid-job", params={"path": str(corpus)}).json()
    assert row["status"] == "failed"
    assert row.get("error_reason") == "orphan_reconciled_dead_pid"


def test_jobs_cancel_queued(corpus: Path) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    jid = "00000000-0000-4000-8000-000000000099"

    def seed(jobs: list) -> None:
        jobs.append(
            {
                "job_id": jid,
                "command_type": "full_incremental_pipeline",
                "status": "queued",
                "created_at": "2026-04-19T12:00:00Z",
                "started_at": None,
                "ended_at": None,
                "pid": None,
                "argv_summary": "[]",
                "exit_code": None,
                "log_relpath": f".viewer/jobs/{jid}.log",
                "error_reason": None,
                "cancel_requested": False,
            }
        )

    with_jobs_locked_mutate(corpus, seed)
    c = client.post(f"/api/jobs/{jid}/cancel", params={"path": str(corpus)})
    assert c.status_code == 200
    assert c.json()["status"] == "cancelled"


# #678 PR-C6: cancel-endpoint coverage gaps surfaced by the test review
# audit — idempotency under double-cancel, and cancel-after-terminal as
# a no-op. The base cancel test above only covers the happy queued
# path. Both cases below should NOT 4xx; cancel is documented as
# idempotent against terminal states.


def test_jobs_cancel_idempotent_double_cancel(corpus: Path) -> None:
    """Cancelling an already-cancelled job is a no-op that returns the
    terminal record. Avoids 4xx churn in clients that retry."""
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    jid = "00000000-0000-4000-8000-0000000000aa"

    def seed(jobs: list) -> None:
        jobs.append(
            {
                "job_id": jid,
                "command_type": "full_incremental_pipeline",
                "status": "queued",
                "created_at": "2026-04-19T12:00:00Z",
                "started_at": None,
                "ended_at": None,
                "pid": None,
                "argv_summary": "[]",
                "exit_code": None,
                "log_relpath": f".viewer/jobs/{jid}.log",
                "error_reason": None,
                "cancel_requested": False,
            }
        )

    with_jobs_locked_mutate(corpus, seed)

    first = client.post(f"/api/jobs/{jid}/cancel", params={"path": str(corpus)})
    assert first.status_code == 200
    assert first.json()["status"] == "cancelled"

    # Double-cancel: should still be 200 with the same terminal record.
    second = client.post(f"/api/jobs/{jid}/cancel", params={"path": str(corpus)})
    assert second.status_code == 200
    assert second.json()["status"] == "cancelled"
    # Job id stable across calls.
    assert second.json()["job_id"] == jid


def test_jobs_cancel_after_succeeded_is_noop_terminal(corpus: Path) -> None:
    """Cancelling a job that has already reached a terminal state
    (succeeded / failed) returns the existing terminal record without
    re-transitioning. Tests the noop_terminal branch in cancel_job()."""
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    jid = "00000000-0000-4000-8000-0000000000bb"

    def seed(jobs: list) -> None:
        jobs.append(
            {
                "job_id": jid,
                "command_type": "full_incremental_pipeline",
                "status": "succeeded",  # already terminal
                "created_at": "2026-04-19T12:00:00Z",
                "started_at": "2026-04-19T12:01:00Z",
                "ended_at": "2026-04-19T12:05:00Z",
                "pid": None,
                "argv_summary": "[]",
                "exit_code": 0,
                "log_relpath": f".viewer/jobs/{jid}.log",
                "error_reason": None,
                "cancel_requested": False,
            }
        )

    with_jobs_locked_mutate(corpus, seed)

    c = client.post(f"/api/jobs/{jid}/cancel", params={"path": str(corpus)})
    assert c.status_code == 200
    # Status must remain ``succeeded`` — cancel does not overwrite a
    # terminal record. exit_code stays 0.
    assert c.json()["status"] == "succeeded"
    assert c.json()["exit_code"] == 0


def test_jobs_get_unknown_returns_404(corpus: Path) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    r = client.get("/api/jobs/does-not-exist-uuid", params={"path": str(corpus)})
    assert r.status_code == 404


def test_jobs_log_returns_404_when_file_missing(corpus: Path) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    jid = "00000000-0000-4000-8000-000000000088"

    def seed(jobs: list) -> None:
        jobs.append(
            {
                "job_id": jid,
                "command_type": "full_incremental_pipeline",
                "status": "succeeded",
                "created_at": "2026-04-19T12:00:00Z",
                "started_at": "2026-04-19T12:00:01Z",
                "ended_at": "2026-04-19T12:00:02Z",
                "pid": None,
                "argv_summary": "[]",
                "exit_code": 0,
                "log_relpath": f".viewer/jobs/{jid}.log",
                "error_reason": None,
                "cancel_requested": False,
            }
        )

    with_jobs_locked_mutate(corpus, seed)
    r = client.get(f"/api/jobs/{jid}/log", params={"path": str(corpus)})
    assert r.status_code == 404


def test_jobs_cancel_unknown_returns_404(corpus: Path) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    r = client.post(
        "/api/jobs/00000000-0000-4000-8000-000000000077/cancel", params={"path": str(corpus)}
    )
    assert r.status_code == 404


def test_jobs_reconcile_wall_clock_stale(monkeypatch: pytest.MonkeyPatch, corpus: Path) -> None:
    monkeypatch.setenv("PODCAST_JOB_STALE_SECONDS", "120")
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)

    def seed(jobs: list) -> None:
        jobs.append(
            {
                "job_id": "stale-wall",
                "command_type": "full_incremental_pipeline",
                "status": "running",
                "created_at": "2000-01-01T00:00:00Z",
                "started_at": "2000-01-01T00:00:01Z",
                "ended_at": None,
                "pid": os.getpid(),
                "argv_summary": "[]",
                "exit_code": None,
                "log_relpath": ".viewer/jobs/stale-wall.log",
                "error_reason": None,
                "cancel_requested": False,
            }
        )

    with_jobs_locked_mutate(corpus, seed)
    rec = client.post("/api/jobs/reconcile", params={"path": str(corpus)})
    assert rec.status_code == 200
    assert rec.json()["updated"] >= 1
    row = client.get("/api/jobs/stale-wall", params={"path": str(corpus)}).json()
    assert row["status"] == "stale"


def test_jobs_docker_mode_rejects_missing_pipeline_install_extras(
    monkeypatch: pytest.MonkeyPatch, corpus: Path
) -> None:
    monkeypatch.setenv("PODCAST_PIPELINE_EXEC_MODE", "docker")
    (corpus / "viewer_operator.yaml").write_text("max_episodes: 1\n", encoding="utf-8")
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    r = client.post("/api/jobs", params={"path": str(corpus)})
    assert r.status_code == 400
    assert "pipeline_install_extras" in str(r.json().get("detail", ""))


def test_jobs_docker_mode_accepts_pipeline_install_extras(
    monkeypatch: pytest.MonkeyPatch, corpus: Path, fake_factory_immediate: object
) -> None:
    monkeypatch.setenv("PODCAST_PIPELINE_EXEC_MODE", "docker")
    (corpus / "viewer_operator.yaml").write_text(
        "pipeline_install_extras: ml\nmax_episodes: 1\n", encoding="utf-8"
    )
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    app.state.jobs_subprocess_factory = fake_factory_immediate
    client = TestClient(app)
    r = client.post("/api/jobs", params={"path": str(corpus)})
    assert r.status_code == 202


def test_jobs_submit_omits_queue_position_when_snapshot_has_non_int(
    corpus: Path, fake_factory_immediate: object
) -> None:
    jid = "00000000-0000-4000-8000-00000000000b"
    queued_rec = {"job_id": jid, "status": "queued"}
    snap = [{"job_id": jid, "queue_position": "4", "status": "queued"}]
    (corpus / "viewer_operator.yaml").write_text("max_episodes: 1\n", encoding="utf-8")

    with patch.object(jobs_mod, "enqueue_pipeline_job", return_value=queued_rec):
        with patch.object(jobs_mod, "list_jobs_snapshot", return_value=snap):
            app = create_app(corpus, static_dir=False, enable_jobs_api=True)
            app.state.jobs_subprocess_factory = fake_factory_immediate
            client = TestClient(app)
            r = client.post("/api/jobs", params={"path": str(corpus)})
    assert r.status_code == 202
    assert r.json().get("queue_position") is None


def test_jobs_submit_includes_queue_position_from_snapshot_when_queued(
    corpus: Path, fake_factory_immediate: object
) -> None:
    """``POST /api/jobs`` copies ``queue_position`` from ``list_jobs_snapshot`` for queued rows."""
    jid = "00000000-0000-4000-8000-00000000000a"
    queued_rec = {"job_id": jid, "status": "queued"}
    snap = [{"job_id": jid, "queue_position": 4, "status": "queued"}]
    (corpus / "viewer_operator.yaml").write_text("max_episodes: 1\n", encoding="utf-8")

    with patch.object(jobs_mod, "enqueue_pipeline_job", return_value=queued_rec):
        with patch.object(jobs_mod, "list_jobs_snapshot", return_value=snap):
            app = create_app(corpus, static_dir=False, enable_jobs_api=True)
            app.state.jobs_subprocess_factory = fake_factory_immediate
            client = TestClient(app)
            r = client.post("/api/jobs", params={"path": str(corpus)})
    assert r.status_code == 202
    assert r.json()["queue_position"] == 4


def test_jobs_log_routes_map_job_log_path_error_to_http(
    corpus: Path, fake_factory_immediate: object
) -> None:
    """``_resolved_job_log_path`` maps ``JobLogPathError`` to ``HTTPException``."""
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    app.state.jobs_subprocess_factory = fake_factory_immediate
    client = TestClient(app)
    jid = "00000000-0000-4000-8000-0000000000c1"
    err = jobs_mod.JobLogPathError(404, "log path test detail")
    with patch.object(
        jobs_mod,
        "resolve_pipeline_job_log_path",
        AsyncMock(side_effect=err),
    ):
        r_log = client.get(f"/api/jobs/{jid}/log", params={"path": str(corpus)})
        assert r_log.status_code == 404
        assert r_log.json().get("detail") == "log path test detail"
        r_sub = client.get("/api/jobs/subprocess-log", params={"path": str(corpus), "job_id": jid})
        assert r_sub.status_code == 404
        r_tail = client.get(
            f"/api/jobs/{jid}/log-tail",
            params={"path": str(corpus), "max_bytes": 4096},
        )
        assert r_tail.status_code == 404
        r_tail_q = client.get(
            "/api/jobs/subprocess-log-tail",
            params={"path": str(corpus), "job_id": jid, "max_bytes": 4096},
        )
        assert r_tail_q.status_code == 404


def test_jobs_log_tail_rejects_max_bytes_below_minimum(corpus: Path) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    r = client.get(
        "/api/jobs/subprocess-log-tail",
        params={
            "path": str(corpus),
            "job_id": "00000000-0000-4000-8000-0000000000c2",
            "max_bytes": 100,
        },
    )
    assert r.status_code == 422
    r2 = client.get(
        "/api/jobs/00000000-0000-4000-8000-0000000000c2/log-tail",
        params={"path": str(corpus), "max_bytes": 100},
    )
    assert r2.status_code == 422


def test_jobs_log_tail_uses_default_max_bytes_when_omitted(
    corpus: Path, fake_factory_immediate: object
) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    app.state.jobs_subprocess_factory = fake_factory_immediate
    client = TestClient(app)
    r = client.post("/api/jobs", params={"path": str(corpus)})
    jid = r.json()["job_id"]
    tail = client.get(f"/api/jobs/{jid}/log-tail", params={"path": str(corpus)})
    assert tail.status_code == 200
    assert "truncated" in tail.json()


def test_jobs_subprocess_log_404_for_unknown_job(corpus: Path) -> None:
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    r = client.get(
        "/api/jobs/subprocess-log",
        params={"path": str(corpus), "job_id": "00000000-0000-4000-8000-00000000dead"},
    )
    assert r.status_code == 404


def test_jobs_docker_mode_accepts_pipeline_install_extras_llm(
    monkeypatch: pytest.MonkeyPatch, corpus: Path, fake_factory_immediate: object
) -> None:
    monkeypatch.setenv("PODCAST_PIPELINE_EXEC_MODE", "docker")
    (corpus / "viewer_operator.yaml").write_text(
        "pipeline_install_extras: llm\nmax_episodes: 1\n", encoding="utf-8"
    )
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    app.state.jobs_subprocess_factory = fake_factory_immediate
    client = TestClient(app)
    r = client.post("/api/jobs", params={"path": str(corpus)})
    assert r.status_code == 202


def test_jobs_rejects_an_unknown_request_profile(corpus: Path) -> None:
    """#1872: the per-request override is allowlist-gated at the API boundary.

    Rejected BEFORE anything is enqueued — a job that ran on defaults while its submitter
    believed it was on another profile is the silent mismatch this endpoint must not allow.
    """
    app = create_app(corpus, static_dir=False, enable_jobs_api=True)
    client = TestClient(app)
    before = len(client.get("/api/jobs", params={"path": str(corpus)}).json().get("jobs", []))

    r = client.post("/api/jobs", params={"path": str(corpus), "profile": "no-such-profile-xyz"})
    assert r.status_code == 400
    assert "not in the available profiles" in r.json().get("detail", "")

    after = client.get("/api/jobs", params={"path": str(corpus)}).json().get("jobs", [])
    assert len(after) == before, "a rejected profile must not leave a job behind"


class TestSecretsPreflightCoversEveryProfileLayer:
    """#1874 W6: a run's providers now come from three layers; all must be preflighted.

    The documented guarantee is "missing secret → 400, no container spawned". It held only
    for the corpus YAML's own profile. A per-request override and per-feed pins both change
    which providers a run needs, and neither reached the check — the batch feed-pin case was
    worst: no validation anywhere, so it died mid-run after earlier feeds had spent money.
    """

    def _corpus_with_pin(self, tmp_path: Path, pinned_profile: str) -> Path:
        (tmp_path / "viewer_operator.yaml").write_text(
            "profile: cloud_balanced\n", encoding="utf-8"
        )
        (tmp_path / "feeds.spec.yaml").write_text(
            "feeds:\n"
            "  - url: https://plain.example/f.xml\n    audience: public\n"
            f"  - url: https://pinned.example/f.xml\n    audience: public\n    profile: {pinned_profile}\n",
            encoding="utf-8",
        )
        return tmp_path

    def test_a_feed_pin_missing_its_key_is_rejected_at_submit(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        # cloud_balanced needs Deepgram; the pinned DGX profile needs Deepgram too (its ASR
        # fallback) — withhold it and the pin must be caught BEFORE anything is enqueued.
        monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
        corpus = self._corpus_with_pin(tmp_path, "cloud_with_dgx_primary")
        app = create_app(corpus, static_dir=False, enable_jobs_api=True)
        client = TestClient(app)

        r = client.post("/api/jobs", params={"path": str(corpus)})
        assert r.status_code == 400, r.text
        assert "API key required" in r.json().get("detail", "")

    def test_pins_are_discovered_for_a_batch_and_scoped_for_a_single_feed(
        self, tmp_path: Path
    ) -> None:
        from podcast_scraper.server.routes.jobs import _feed_pinned_profiles

        corpus = self._corpus_with_pin(tmp_path, "cloud_with_dgx_primary")
        assert _feed_pinned_profiles(corpus, None) == ["cloud_with_dgx_primary"]
        assert _feed_pinned_profiles(corpus, "https://plain.example/f.xml") == []
        assert _feed_pinned_profiles(corpus, "https://pinned.example/f.xml") == [
            "cloud_with_dgx_primary"
        ]

    def test_a_malformed_spec_does_not_block_submission(self, tmp_path: Path) -> None:
        from podcast_scraper.server.routes.jobs import _feed_pinned_profiles

        (tmp_path / "feeds.spec.yaml").write_text("feeds: [ this is not: valid", encoding="utf-8")
        assert _feed_pinned_profiles(tmp_path, None) == []
