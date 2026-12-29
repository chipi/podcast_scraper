"""Integration tests for the enrichment HTTP route module."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from podcast_scraper.server.app import create_app
from podcast_scraper.server.routes import enrichment as enrichment_route

pytestmark = pytest.mark.integration


class _FakeProc:
    """A finished child: submit tests check the job row, never a real ``enrich`` run."""

    pid = 91501

    async def wait(self) -> int:
        return 0


async def _fake_spawn(argv, corpus_root: Path, log_abs: Path):  # noqa: ARG001
    # Without a factory the route spawned a real ``python -m podcast_scraper.cli enrich`` in
    # the TestClient's per-request event loop; the loop closed with the child's transport still
    # open and its GC raised "Event loop is closed" at teardown (2026-10-28).
    log_abs.parent.mkdir(parents=True, exist_ok=True)
    log_abs.write_bytes(b"fake-log\n")
    return _FakeProc()


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    """A corpus directory with the minimal layout the routes expect."""
    (tmp_path / "metadata").mkdir()
    return tmp_path


@pytest.fixture()
def app(corpus: Path) -> FastAPI:
    """An ``enable_jobs_api=True`` app rooted at the test corpus, spawning no real child."""
    application: FastAPI = create_app(corpus, static_dir=False, enable_jobs_api=True)
    application.state.jobs_subprocess_factory = _fake_spawn
    return application


# ---------------------------------------------------------------------------
# Router mount + auth gating
# ---------------------------------------------------------------------------


def test_enrichment_router_not_mounted_when_jobs_api_disabled(corpus: Path) -> None:
    """Without the jobs_api gate the router isn't registered → 404."""
    app = create_app(corpus, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/enrichment/status", params={"path": str(corpus)})
    assert r.status_code == 404


def test_enrichment_status_returns_no_status_payload_for_fresh_corpus(
    app: FastAPI, corpus: Path
) -> None:
    client = TestClient(app)
    r = client.get("/api/enrichment/status", params={"path": str(corpus)})
    assert r.status_code == 200
    body = r.json()
    assert body.get("available") is False
    assert "no status yet" in body.get("reason", "")


def test_enrichment_status_returns_500_when_jobs_api_disabled_on_state(
    tmp_path: Path,
) -> None:
    """Mounting the router but turning jobs_api off → 500 (matches pipeline routes)."""
    app = FastAPI()
    app.state.output_dir = tmp_path
    app.state.jobs_api_enabled = False
    app.include_router(enrichment_route.router, prefix="/api")
    client = TestClient(app)
    r = client.get("/api/enrichment/status", params={"path": str(tmp_path)})
    assert r.status_code == 500
    assert "jobs_api" in r.json().get("detail", "").lower()


def test_enrichment_status_rejects_missing_corpus_path_when_no_anchor(
    tmp_path: Path,
) -> None:
    """When the app has no default anchor and the request omits ``?path=``, → 400."""
    app = FastAPI()
    app.state.output_dir = None  # no anchor
    app.state.jobs_api_enabled = True
    app.include_router(enrichment_route.router, prefix="/api")
    client = TestClient(app)
    r = client.get("/api/enrichment/status")
    assert r.status_code == 400


# ---------------------------------------------------------------------------
# /api/jobs/enrichment — POST
# ---------------------------------------------------------------------------


def test_submit_enrichment_job_returns_202_with_job_id(app: FastAPI, corpus: Path) -> None:
    # A submit with nothing to resolve an enricher from is a 400 (no profile, no enrichers block).
    (corpus / "viewer_operator.yaml").write_text("profile: airgapped_thin\n", encoding="utf-8")
    client = TestClient(app)
    r = client.post(
        "/api/jobs/enrichment",
        params={"path": str(corpus)},
        json={"corpus_only": True},
    )
    assert r.status_code == 202
    body = r.json()
    assert body["job_id"]
    assert body["status"] in ("running", "queued")
    assert body["corpus_path"]


def test_submit_enrichment_job_accepts_empty_body(app: FastAPI, corpus: Path) -> None:
    # A submit with nothing to resolve an enricher from is a 400 (no profile, no enrichers block).
    (corpus / "viewer_operator.yaml").write_text("profile: airgapped_thin\n", encoding="utf-8")
    client = TestClient(app)
    r = client.post("/api/jobs/enrichment", params={"path": str(corpus)})
    assert r.status_code == 202


def test_submit_enrichment_job_persists_command_type_in_jobs_list(
    app: FastAPI, corpus: Path
) -> None:
    # A submit with nothing to resolve an enricher from is a 400 (no profile, no enrichers block).
    (corpus / "viewer_operator.yaml").write_text("profile: airgapped_thin\n", encoding="utf-8")
    client = TestClient(app)
    submit = client.post(
        "/api/jobs/enrichment",
        params={"path": str(corpus)},
        json={"only": ["topic_cooccurrence"]},
    )
    assert submit.status_code == 202
    job_id = submit.json()["job_id"]
    # The new enrichment job appears in the shared /api/jobs registry
    # with command_type = corpus_enrichment.
    listing = client.get("/api/jobs", params={"path": str(corpus)})
    assert listing.status_code == 200
    jobs = listing.json().get("jobs") or []
    matching = [j for j in jobs if j["job_id"] == job_id]
    assert matching, f"enrichment job {job_id} missing from /api/jobs"
    assert matching[0]["command_type"] == "corpus_enrichment"


# ---------------------------------------------------------------------------
# /api/enrichment/health — GET + POST re-enable
# ---------------------------------------------------------------------------


def test_get_health_empty_for_fresh_corpus(app: FastAPI, corpus: Path) -> None:
    client = TestClient(app)
    r = client.get("/api/enrichment/health", params={"path": str(corpus)})
    assert r.status_code == 200
    assert r.json() == {"enrichers": {}}


def test_get_health_with_enricher_id_filter_missing(app: FastAPI, corpus: Path) -> None:
    client = TestClient(app)
    r = client.get(
        "/api/enrichment/health",
        params={"path": str(corpus), "enricher_id": "unknown_enricher"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is False


def test_post_re_enable_persists_to_health_file(app: FastAPI, corpus: Path) -> None:
    from podcast_scraper.enrichment.health import HealthRegistry
    from podcast_scraper.enrichment.paths import enrichment_health_path

    # Seed an auto-disabled record on disk.
    reg = HealthRegistry(corpus)
    h = reg.get("x")
    h.auto_disabled = True
    h.auto_disabled_reason = "burned in prod"
    h.consecutive_failures = 5
    reg.save()

    client = TestClient(app)
    r = client.post(
        "/api/enrichment/health/x/re-enable",
        params={"path": str(corpus)},
        json={"reason": "operator confirmed transient HF outage"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["enricher_id"] == "x"
    assert body["auto_disabled"] is False
    assert body["consecutive_failures"] == 0

    # Persisted to disk.
    persisted = json.loads(enrichment_health_path(corpus).read_text())
    assert persisted["enrichers"]["x"]["auto_disabled"] is False


def test_post_re_enable_works_with_empty_body(app: FastAPI, corpus: Path) -> None:
    client = TestClient(app)
    r = client.post(
        "/api/enrichment/health/topic_similarity/re-enable",
        params={"path": str(corpus)},
    )
    # Even when no body, the route should accept defaults.
    assert r.status_code == 200


def test_post_re_enable_rejects_oversized_reason(app: FastAPI, corpus: Path) -> None:
    """HealthReEnableRequest.reason has a 500-char cap (Pydantic Field max_length)."""
    client = TestClient(app)
    too_long = "x" * 501
    r = client.post(
        "/api/enrichment/health/topic_similarity/re-enable",
        params={"path": str(corpus)},
        json={"reason": too_long},
    )
    assert r.status_code == 422  # FastAPI validation error


def test_post_re_enable_emits_jsonl_event(app: FastAPI, corpus: Path) -> None:
    """Manual recovery must leave an enrichment.health.re_enabled audit row."""
    client = TestClient(app)
    r = client.post(
        "/api/enrichment/health/x/re-enable",
        params={"path": str(corpus)},
        json={"reason": "operator override"},
    )
    assert r.status_code == 200
    jsonl = corpus / "enrichments" / "run.jsonl"
    assert jsonl.is_file()
    events = [json.loads(line) for line in jsonl.read_text().splitlines() if line]
    re_enabled = [e for e in events if e["event_type"] == "enrichment.health.re_enabled"]
    assert re_enabled, "missing enrichment.health.re_enabled event"
    assert re_enabled[-1]["enricher_id"] == "x"
    assert re_enabled[-1]["reason"] == "operator override"


# ---------------------------------------------------------------------------
# /api/enrichment/run-summary
# ---------------------------------------------------------------------------


def test_get_run_summary_returns_no_run_for_fresh_corpus(app: FastAPI, corpus: Path) -> None:
    client = TestClient(app)
    r = client.get("/api/enrichment/run-summary", params={"path": str(corpus)})
    assert r.status_code == 200
    body = r.json()
    assert body.get("available") is False


def test_get_run_summary_returns_payload_after_executor_run(app: FastAPI, corpus: Path) -> None:
    """Run the executor in-process so the run_summary file exists, then query the route.

    Uses a REAL enricher: an empty configured set now raises rather than reporting success
    (#1648). This test is about the route serving the summary file, not about the no-op path,
    and an empty set was only ever incidental here.
    """
    import asyncio

    from podcast_scraper.enrichment.enrichers import register_deterministic_enrichers
    from podcast_scraper.enrichment.executor import EnrichmentExecutor
    from podcast_scraper.enrichment.protocol import EnricherSet
    from podcast_scraper.enrichment.registry import EnricherRegistry

    registry = EnricherRegistry()
    register_deterministic_enrichers(registry)
    executor = EnrichmentExecutor(
        corpus_root=corpus,
        registry=registry,
        enricher_set=EnricherSet(enabled_enrichers=["topic_cooccurrence_corpus"]),
    )
    asyncio.run(executor.run())

    client = TestClient(app)
    r = client.get("/api/enrichment/run-summary", params={"path": str(corpus)})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "per_enricher" in body


# ---------------------------------------------------------------------------
# /api/enrichment/events
# ---------------------------------------------------------------------------


def test_get_events_returns_empty_for_fresh_corpus(app: FastAPI, corpus: Path) -> None:
    client = TestClient(app)
    r = client.get("/api/enrichment/events", params={"path": str(corpus)})
    assert r.status_code == 200
    body = r.json()
    assert body == {"events": [], "count": 0}


def test_get_events_filters_by_enricher_id_and_event_type(app: FastAPI, corpus: Path) -> None:
    """Pre-populate run.jsonl with mixed events, then verify filtering."""
    jsonl = corpus / "enrichments" / "run.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    events = [
        {"event_type": "enrichment.run.started", "run_id": "r1"},
        {
            "event_type": "enrichment.enricher.started",
            "enricher_id": "topic_cooccurrence",
            "run_id": "r1",
        },
        {
            "event_type": "enrichment.enricher.completed",
            "enricher_id": "topic_cooccurrence",
            "status": "ok",
            "run_id": "r1",
        },
        {
            "event_type": "enrichment.enricher.started",
            "enricher_id": "topic_consensus",
            "run_id": "r1",
        },
    ]
    jsonl.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    client = TestClient(app)

    # Filter by enricher_id.
    r = client.get(
        "/api/enrichment/events",
        params={"path": str(corpus), "enricher_id": "topic_cooccurrence"},
    )
    assert r.status_code == 200
    ids = [e.get("enricher_id") for e in r.json()["events"]]
    assert set(ids) == {"topic_cooccurrence"}

    # Filter by event_type.
    r = client.get(
        "/api/enrichment/events",
        params={"path": str(corpus), "event_type": "enrichment.run.started"},
    )
    assert r.status_code == 200
    types = [e["event_type"] for e in r.json()["events"]]
    assert types == ["enrichment.run.started"]


def test_get_events_respects_limit(app: FastAPI, corpus: Path) -> None:
    jsonl = corpus / "enrichments" / "run.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl.write_text(
        "\n".join(
            json.dumps({"event_type": "enrichment.enricher.started", "i": i}) for i in range(20)
        )
        + "\n",
        encoding="utf-8",
    )
    client = TestClient(app)
    r = client.get("/api/enrichment/events", params={"path": str(corpus), "limit": 5})
    assert r.status_code == 200
    assert r.json()["count"] == 5


# ---------------------------------------------------------------------------
# /api/enrichment/metrics
# ---------------------------------------------------------------------------


def test_get_metrics_returns_empty_payload_for_fresh_corpus(app: FastAPI, corpus: Path) -> None:
    client = TestClient(app)
    r = client.get("/api/enrichment/metrics", params={"path": str(corpus)})
    assert r.status_code == 200
    assert r.json() == {"window": "24h", "per_enricher": {}, "window_rollup": {}}


def test_get_metrics_rolls_up_the_window_from_the_event_log(
    app: FastAPI, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window was echoed and ignored: the payload was the last run's summary whatever window
    was asked. ``window_rollup`` aggregates the per-enricher outcomes of the runs inside the
    window (``enrichment_runs``, one row per run)."""
    from datetime import datetime, timedelta, timezone

    from podcast_scraper.db import intents

    now = datetime.now(timezone.utc)

    def run(hours_ago: float, enricher: str, status: str, ms: int) -> dict:
        return {
            "natural_id": f"{enricher}-{hours_ago}",
            "finished_at": now - timedelta(hours=hours_ago),
            "summary": {
                "per_enricher": {
                    enricher: {
                        "status": status,
                        "duration_ms": ms,
                        "records_written": 3,
                        "retries": 1 if status != "ok" else 0,
                    }
                }
            },
        }

    runs = [
        run(30, "insight_density", "ok", 9000),  # outside 24h
        run(3, "grounding_rate", "ok", 50),
        run(2, "insight_density", "failed", 300),
        run(1, "insight_density", "ok", 100),
    ]
    monkeypatch.setattr(
        intents,
        "enrichment_runs_since",
        lambda _conn, cutoff: [r for r in runs if r["finished_at"] >= cutoff],
    )
    client = TestClient(app)
    body = client.get("/api/enrichment/metrics", params={"path": str(corpus)}).json()
    roll = body["window_rollup"]
    assert set(roll) == {"insight_density", "grounding_rate"}
    assert roll["insight_density"]["runs"] == 2
    assert roll["insight_density"]["failed"] == 1
    assert roll["insight_density"]["mean_duration_ms"] == 200
    assert roll["insight_density"]["records_written"] == 6
    assert roll["insight_density"]["retries"] == 1
    one = client.get(
        "/api/enrichment/metrics", params={"path": str(corpus), "window": "90m"}
    ).json()["window_rollup"]
    assert one["insight_density"]["runs"] == 1


def test_get_metrics_with_window_param(app: FastAPI, corpus: Path) -> None:
    client = TestClient(app)
    r = client.get("/api/enrichment/metrics", params={"path": str(corpus), "window": "1h"})
    assert r.status_code == 200
    assert r.json()["window"] == "1h"


# ---------------------------------------------------------------------------
# #1921 — health must distinguish "switched off" from "healthy and idle"
# ---------------------------------------------------------------------------
# Five of prod's nine enrichers were operator-disabled for 8-9 days while every health field read
# green: auto_disabled false, circuit closed, consecutive_failures 0. ``auto_disabled`` only
# covers the failure-driven path; nothing covered the operator one, so "off" and "fine" were
# indistinguishable in the payload an operator or dashboard actually reads.


def _seed_health(corpus: Path, enricher_id: str, *, last_run_at: str | None = None) -> None:
    from podcast_scraper.enrichment.health import HealthRegistry

    reg = HealthRegistry(corpus)
    h = reg.get(enricher_id)
    h.last_status = "ok"
    if last_run_at is not None:
        h.last_run_at = last_run_at
    reg.save()


def _write_operator_yaml(corpus: Path, body: str) -> None:
    (corpus / "viewer_operator.yaml").write_text(body, encoding="utf-8")


def test_health_reports_operator_disabled(app: FastAPI, corpus: Path) -> None:
    """The regression: an enricher turned off in config must not read as healthy."""
    _seed_health(corpus, "topic_consensus")
    _write_operator_yaml(
        corpus,
        "enrichment:\n"
        "  enabled: true\n"
        "  enrichers:\n"
        "    topic_consensus:\n"
        "      enabled: false\n",
    )
    client = TestClient(app)
    r = client.get("/api/enrichment/health", params={"path": str(corpus)})
    assert r.status_code == 200
    row = r.json()["enrichers"]["topic_consensus"]
    assert row["enabled"] is False
    assert row["disabled_by"] == "operator"
    # The old fields still read green — which is exactly why the new ones are needed.
    assert row["auto_disabled"] is False
    assert row["circuit_state"] == "closed"


def test_health_reports_enabled_enricher_as_running(app: FastAPI, corpus: Path) -> None:
    _seed_health(corpus, "insight_density")
    _write_operator_yaml(
        corpus,
        "enrichment:\n  enabled: true\n  enrichers:\n    insight_density: {}\n",
    )
    client = TestClient(app)
    row = client.get("/api/enrichment/health", params={"path": str(corpus)}).json()["enrichers"][
        "insight_density"
    ]
    assert row["enabled"] is True
    assert row["disabled_by"] is None


def test_health_reports_auto_disabled_via_disabled_by(app: FastAPI, corpus: Path) -> None:
    """``disabled_by`` documented ``auto`` from day one and could never return it.

    The field's whole job is to name WHICH mechanism switched an enricher off, because the two
    have different remedies — ``operator`` is a config edit, ``auto`` is the re-enable endpoint
    once the underlying failure is fixed. It was computed from the resolved CONFIG map alone,
    which knows nothing about the circuit breaker, so an auto-disabled enricher reported
    ``enabled: true, disabled_by: null``: the field claiming it was running at the exact moment
    the operator most needed to be told otherwise.
    """
    from podcast_scraper.enrichment.health import HealthRegistry

    reg = HealthRegistry(corpus)
    h = reg.get("topic_similarity")
    h.last_status = "error"
    h.auto_disabled = True
    h.auto_disabled_reason = "3 consecutive failures"
    reg.save()
    # Config says ON — so only the circuit breaker knows, which is the whole point.
    _write_operator_yaml(
        corpus,
        "enrichment:\n  enabled: true\n  enrichers:\n    topic_similarity:\n      enabled: true\n",
    )
    client = TestClient(app)
    row = client.get("/api/enrichment/health", params={"path": str(corpus)}).json()["enrichers"][
        "topic_similarity"
    ]
    assert row["auto_disabled"] is True
    assert row["enabled"] is False, "config said enabled: true — the breaker has to win"
    assert row["disabled_by"] == "auto", (
        "reported as running (or as an operator decision) while auto-disabled — the operator is "
        "sent to edit config when the fix is the re-enable endpoint"
    )


def test_auto_disabled_outranks_an_operator_disable(app: FastAPI, corpus: Path) -> None:
    """Both off: report the one that actually unblocks it."""
    from podcast_scraper.enrichment.health import HealthRegistry

    reg = HealthRegistry(corpus)
    h = reg.get("topic_consensus")
    h.last_status = "error"
    h.auto_disabled = True
    reg.save()
    _write_operator_yaml(
        corpus,
        "enrichment:\n  enabled: true\n  enrichers:\n    topic_consensus:\n      enabled: false\n",
    )
    client = TestClient(app)
    row = client.get("/api/enrichment/health", params={"path": str(corpus)}).json()["enrichers"][
        "topic_consensus"
    ]
    assert row["disabled_by"] == "auto"


def test_health_reports_unknown_rather_than_guessing_enabled(app: FastAPI, corpus: Path) -> None:
    """No config on disk must yield ``None``, never an optimistic ``True``.

    A wrong "on" is the failure this closes; reporting unknown is the safe direction.
    """
    _seed_health(corpus, "grounding_rate")
    client = TestClient(app)
    row = client.get("/api/enrichment/health", params={"path": str(corpus)}).json()["enrichers"][
        "grounding_rate"
    ]
    assert row["enabled"] is None
    assert row["disabled_by"] is None


def test_health_exposes_staleness(app: FastAPI, corpus: Path) -> None:
    """A corpus can outgrow an enricher's last run with no field saying so."""
    from datetime import datetime, timedelta, timezone

    old = (datetime.now(timezone.utc) - timedelta(days=9)).strftime("%Y-%m-%dT%H:%M:%SZ")
    _seed_health(corpus, "topic_similarity", last_run_at=old)
    client = TestClient(app)
    row = client.get("/api/enrichment/health", params={"path": str(corpus)}).json()["enrichers"][
        "topic_similarity"
    ]
    assert row["stale_days"] == 9


def test_health_stale_days_none_when_never_run(app: FastAPI, corpus: Path) -> None:
    _seed_health(corpus, "never_ran")
    client = TestClient(app)
    row = client.get("/api/enrichment/health", params={"path": str(corpus)}).json()["enrichers"][
        "never_ran"
    ]
    assert row["stale_days"] is None


# ---------------------------------------------------------------------------
# Submit fails fast when no enricher can resolve (stack test, 2026-10-28)
# ---------------------------------------------------------------------------
#
# ``stack-enrichment-job-flow.spec.ts`` posted ``{corpus_only: true}`` against a seeded operator
# YAML with no ``profile:``; the route answered 202, ``derive_enrichment_job_params`` gave
# ``(None, False)``, and the child failed on every run with "resolved ZERO enrichers" (#1648)
# while nothing noticed. Like a disallowed profile, a configuration with nothing to run is a 400.


def test_submit_enrichment_job_400_without_operator_yaml(app: FastAPI, corpus: Path) -> None:
    client = TestClient(app)
    r = client.post(
        "/api/jobs/enrichment", params={"path": str(corpus)}, json={"corpus_only": True}
    )
    assert r.status_code == 400
    assert "profile" in r.json()["detail"]


def test_submit_enrichment_job_400_when_operator_yaml_has_no_profile(
    app: FastAPI, corpus: Path
) -> None:
    _write_operator_yaml(corpus, "max_episodes: 4\nworkers: 1\n")
    client = TestClient(app)
    r = client.post(
        "/api/jobs/enrichment", params={"path": str(corpus)}, json={"corpus_only": True}
    )
    assert r.status_code == 400
    assert "profile" in r.json()["detail"]


def test_submit_enrichment_job_202_with_enrichers_block_and_no_profile(
    app: FastAPI, corpus: Path
) -> None:
    _write_operator_yaml(
        corpus,
        "enrichment:\n  enabled: true\n  enrichers:\n    insight_density:\n      enabled: true\n",
    )
    client = TestClient(app)
    r = client.post(
        "/api/jobs/enrichment", params={"path": str(corpus)}, json={"corpus_only": True}
    )
    assert r.status_code == 202


def test_submit_enrichment_job_202_with_profile(app: FastAPI, corpus: Path) -> None:
    _write_operator_yaml(corpus, "profile: airgapped_thin\n")
    client = TestClient(app)
    r = client.post(
        "/api/jobs/enrichment", params={"path": str(corpus)}, json={"corpus_only": True}
    )
    assert r.status_code == 202


@pytest.mark.app
def test_a_malformed_window_is_a_400() -> None:
    from fastapi import HTTPException

    from podcast_scraper.server.routes.enrichment import _window_seconds

    assert _window_seconds("90m") == 5400 and _window_seconds(" 7d ") == 604800
    with pytest.raises(HTTPException) as e:
        _window_seconds("yesterday")
    assert e.value.status_code == 400


@pytest.mark.app
def test_the_rollup_skips_lines_it_cannot_use(tmp_path) -> None:
    from podcast_scraper.server.routes.enrichment import _window_rollup

    assert _window_rollup(tmp_path, "24h", None) == {}  # no event log at all
    now = datetime.now(timezone.utc)
    ok_ts = (now - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S")  # naive: taken as UTC
    lines = [
        "not json",
        json.dumps(["a", "list"]),
        json.dumps({"event_type": "enrichment.enricher.completed", "ts": ok_ts, "enricher_id": 7}),
        json.dumps(
            {"event_type": "enrichment.enricher.completed", "ts": "garbage", "enricher_id": "a"}
        ),
        json.dumps(
            {
                "event_type": "enrichment.enricher.completed",
                "ts": ok_ts,
                "enricher_id": "b",
                "status": "ok",
                "duration_ms": 10,
            }
        ),
        json.dumps(
            {
                "event_type": "enrichment.enricher.completed",
                "ts": ok_ts,
                "enricher_id": "a",
                "status": "ok",
                "duration_ms": 30,
            }
        ),
    ]
    (tmp_path / "enrichments").mkdir()
    (tmp_path / "enrichments" / "run.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    roll = _window_rollup(tmp_path, "1h", "a")
    assert set(roll) == {"a"}
    assert (roll["a"]["runs"], roll["a"]["mean_duration_ms"], roll["a"]["max_duration_ms"]) == (
        1,
        30,
        30,
    )
