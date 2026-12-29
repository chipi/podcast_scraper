"""End-to-end resilience integration tests for the EnrichmentExecutor.

These drive the executor with ``ScriptedEnricher`` fixtures to exercise
retry / circuit / timeout / cost-cap interactions in one go — the
per-piece unit tests in ``tests/unit/enrichment/`` cover the components
in isolation; this file proves they compose correctly when the executor
runs them.

Tests are marked ``integration`` and never touch the network.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

from podcast_scraper.enrichment.executor import EnrichmentExecutor, ExecutorOptions
from podcast_scraper.enrichment.protocol import (
    EnricherResult,
    EnricherSet,
    EnricherTier,
    STATUS_CANCELLED,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_QUARANTINED,
)
from podcast_scraper.enrichment.registry import EnricherRegistry
from tests.fixtures.enrichment.mock_scorers import (
    BadInputError,
    DependencyAccessError,
    manifest,
    ModelLoadError,
    ScorerTimeoutError,
    Script,
    ScriptedEnricher,
    SlowEnricher,
)

pytestmark = pytest.mark.integration


def _set(*ids: str) -> EnricherSet:
    return EnricherSet(enabled_enrichers=list(ids))


def _registry(*enrichers) -> EnricherRegistry:
    reg = EnricherRegistry()
    for e in enrichers:
        reg.register(e)
    return reg


def _executor(corpus: Path, reg: EnricherRegistry, eset: EnricherSet) -> EnrichmentExecutor:
    return EnrichmentExecutor(corpus_root=corpus, registry=reg, enricher_set=eset)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ---------------------------------------------------------------------------
# Happy path — no retries, on-disk envelope written
# ---------------------------------------------------------------------------


def test_single_enricher_succeeds_no_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db import enrichment_rows

    published: dict[str, enrichment_rows.RunOutputs] = {}

    def publish(_root: Path, enricher_id: str, *, run: enrichment_rows.RunOutputs) -> str:
        published[enricher_id] = run
        return "published"

    monkeypatch.setattr(enrichment_rows, "publish_after_run", publish)
    enr = ScriptedEnricher(
        manifest=manifest("ok_enricher", writes="ok_enricher.json"),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": "v"})]),
    )
    result = asyncio.run(_executor(tmp_path, _registry(enr), _set("ok_enricher")).run())
    assert result.status == STATUS_OK
    m = result.per_enricher_metrics["ok_enricher"]
    assert m.runs_ok == 1
    assert m.retries_total == 0
    # The envelope goes to the publish; the corpus dir holds no output.
    assert not (tmp_path / "enrichments" / "ok_enricher.json").exists()
    envelope = published["ok_enricher"].envelopes["enrichments/ok_enricher.json"]
    assert envelope["data"] == {"k": "v"}


# ---------------------------------------------------------------------------
# Retry — embedding tier survives 2 transient errors then succeeds
# ---------------------------------------------------------------------------


def test_embedding_retries_then_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Embedding tier policy: max_retries=3. Fail twice with retryable
    errors then succeed → exactly 2 retries recorded, status ok."""
    monkeypatch.setattr("podcast_scraper.enrichment.executor.compute_backoff", lambda *a, **kw: 0.0)
    enr = ScriptedEnricher(
        manifest=manifest("embed_retry", tier=EnricherTier.EMBEDDING, writes="embed_retry.json"),
        script=Script(
            steps=[
                ScorerTimeoutError("transient 1"),
                DependencyAccessError("transient 2"),
                EnricherResult(status=STATUS_OK, data={"vec": [1, 2, 3]}),
            ]
        ),
    )
    result = asyncio.run(_executor(tmp_path, _registry(enr), _set("embed_retry")).run())
    assert result.status == STATUS_OK
    m = result.per_enricher_metrics["embed_retry"]
    assert m.runs_ok == 1
    # The script ran 3 enricher attempts (call_count == 3): 2 raised, then 1 succeeded.
    assert enr.script.call_count == 3
    # JSONL recorded the 2 retry events.
    events = _read_jsonl(tmp_path / "enrichments" / "run.jsonl")
    retry_events = [e for e in events if e["event_type"] == "enrichment.enricher.retry"]
    assert len(retry_events) == 2


# ---------------------------------------------------------------------------
# Non-retryable — BadInputError fails immediately
# ---------------------------------------------------------------------------


def test_bad_input_does_not_retry(tmp_path: Path) -> None:
    enr = ScriptedEnricher(
        manifest=manifest("bad", tier=EnricherTier.EMBEDDING, writes="bad.json"),
        script=Script(steps=[BadInputError("missing artifact")]),
    )
    result = asyncio.run(_executor(tmp_path, _registry(enr), _set("bad")).run())
    assert result.status == STATUS_FAILED
    m = result.per_enricher_metrics["bad"]
    assert m.runs_failed == 1
    assert m.retries_total == 0
    assert not (tmp_path / "enrichments" / "corpus" / "bad.json").is_file()


# ---------------------------------------------------------------------------
# RETRYABLE_ONCE — ModelLoadError retries once then non-retryable
# ---------------------------------------------------------------------------


def test_model_load_retries_once_then_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("podcast_scraper.enrichment.executor.compute_backoff", lambda *a, **kw: 0.0)
    enr = ScriptedEnricher(
        manifest=manifest("loader", tier=EnricherTier.ML, writes="loader.json"),
        script=Script(
            steps=[
                ModelLoadError("oom 1"),
                ModelLoadError("oom 2"),
                ModelLoadError("never reached"),
            ]
        ),
    )
    result = asyncio.run(_executor(tmp_path, _registry(enr), _set("loader")).run())
    assert result.status == STATUS_FAILED
    m = result.per_enricher_metrics["loader"]
    assert m.retries_total == 1
    assert m.runs_failed == 1


# ---------------------------------------------------------------------------
# Circuit opens — embedding tier hits circuit_threshold
# ---------------------------------------------------------------------------


def test_circuit_opens_when_threshold_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("podcast_scraper.enrichment.executor.compute_backoff", lambda *a, **kw: 0.0)
    from podcast_scraper.enrichment.resilience import DEFAULT_POLICIES, TierPolicy

    relaxed = TierPolicy(
        max_retries=10,
        initial_backoff_s=0.0,
        backoff_factor=1.0,
        max_backoff_s=0.0,
        circuit_threshold=5,
        auto_disable_threshold=3,
        concurrency=2,
        default_timeout_s=None,
    )
    monkeypatch.setitem(DEFAULT_POLICIES, EnricherTier.EMBEDDING, relaxed)

    enr = ScriptedEnricher(
        manifest=manifest("circuit_open", tier=EnricherTier.EMBEDDING),
        script=Script(steps=[ScorerTimeoutError(f"t{i}") for i in range(10)]),
    )
    result = asyncio.run(_executor(tmp_path, _registry(enr), _set("circuit_open")).run())
    m = result.per_enricher_metrics["circuit_open"]
    assert m.runs_quarantined == 1
    jsonl = _read_jsonl(tmp_path / "enrichments" / "run.jsonl")
    types = [e.get("event_type") for e in jsonl]
    assert "enrichment.enricher.circuit_opened" in types


# ---------------------------------------------------------------------------
# Hard timeout
# ---------------------------------------------------------------------------


def test_hard_timeout_marks_status_timeout(tmp_path: Path) -> None:
    enr = SlowEnricher(
        manifest=manifest(
            "slow", tier=EnricherTier.DETERMINISTIC, writes="slow.json", expected_duration_s=1
        ),
        delay_s=3.0,
    )
    result = asyncio.run(_executor(tmp_path, _registry(enr), _set("slow")).run())
    m = result.per_enricher_metrics["slow"]
    assert m.runs_timeout == 1
    assert result.status == STATUS_FAILED


class _PollingEnricher:
    """A sync body on a worker thread that polls ``ctx.cancel_event`` every ``tick_s``, as the
    protocol asks of a long body; ``bound`` iterations is the test's own end if nothing stops it.
    Records why it ended and when it started and ended (monotonic)."""

    tick_s = 0.05
    bound = 200

    def __init__(self, eid: str, expected_duration_s: int | None) -> None:
        self.manifest = manifest(eid, writes=f"{eid}.json", expected_duration_s=expected_duration_s)
        self.ended = threading.Event()
        self.why = ""
        self.started_at = 0.0
        self.ended_at = 0.0

    def _body(self, ctx) -> EnricherResult:
        self.started_at = time.monotonic()
        try:
            for _ in range(self.bound):
                if ctx.cancel_event.is_set():
                    self.why = "cancelled"
                    return EnricherResult(status=STATUS_CANCELLED, error="cancel_requested")
                time.sleep(self.tick_s)
            self.why = "bound"
            return EnricherResult(status=STATUS_OK, data={"k": 1})
        finally:
            self.ended_at = time.monotonic()
            self.ended.set()

    async def enrich(self, *, bundle, corpus_root, all_bundles, config, ctx):
        return await asyncio.to_thread(self._body, ctx)


def test_an_in_process_body_polling_the_cancel_event_stops_within_one_tick_of_its_cap(
    tmp_path: Path,
) -> None:
    """The cap cancels the awaiting coroutine only; the thread stops when the event it polls is
    set. Before the per-attempt event nothing set it, and the body ran to its own end."""
    enr = _PollingEnricher("polls", expected_duration_s=1)
    result = asyncio.run(_executor(tmp_path, _registry(enr), _set("polls")).run())
    assert result.per_enricher_metrics["polls"].runs_timeout == 1
    assert enr.ended.wait(5)
    assert enr.why == "cancelled"
    assert enr.ended_at - enr.started_at < 1 + 2 * _PollingEnricher.tick_s + 0.5


def test_the_timeout_of_one_enricher_does_not_cancel_the_next(tmp_path: Path) -> None:
    """The event the cap sets is the attempt's own: an enricher after it starts unset and runs."""
    first = _PollingEnricher("capped", expected_duration_s=1)
    second = ScriptedEnricher(
        manifest=manifest("after", writes="after.json"),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": 2})]),
    )
    result = asyncio.run(
        _executor(tmp_path, _registry(first, second), _set("capped", "after")).run()
    )
    assert first.ended.wait(5) and first.why == "cancelled"
    assert result.per_enricher_metrics["capped"].runs_timeout == 1
    assert result.per_enricher_metrics["after"].runs_ok == 1


def test_a_run_cancelled_part_way_reaches_the_running_attempts_event(tmp_path: Path) -> None:
    """The run's event (Ctrl-C, the run cost cap) is set on the attempt's event too, so a body
    still polling stops at its next tick."""
    enr = _PollingEnricher("long", expected_duration_s=30)

    async def go() -> None:
        task = asyncio.create_task(_executor(tmp_path, _registry(enr), _set("long")).run())
        while not enr.started_at:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert enr.ended.wait(5)
    assert enr.why == "cancelled"
    assert enr.ended_at - enr.started_at < 2


def test_the_run_cost_cap_set_by_another_enricher_reaches_a_running_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's event set from elsewhere in the run (another enricher passing the run cost cap,
    while this one is still awaited) is set on this attempt's event too."""
    poller = _PollingEnricher("long", expected_duration_s=30)
    spent = {"done": False}

    class Spender:
        manifest = manifest("spender", tier=EnricherTier.LLM, writes="spender.json")

        async def enrich(self, *, bundle, corpus_root, all_bundles, config, ctx):
            while not poller.started_at:
                await asyncio.sleep(0.01)
            spent["done"] = True
            return EnricherResult(status=STATUS_OK, data={"k": 1})

    from podcast_scraper.enrichment import resilience as res_mod

    monkeypatch.setattr(
        res_mod.CostCapState, "run_wide_cap_exceeded", lambda self, max_total: spent["done"]
    )
    asyncio.run(
        _executor(tmp_path, _registry(poller, Spender()), _set("long", "spender")).run(
            options=ExecutorOptions(max_total_cost_usd_per_run=0.50, fail_on_run_cost_cap=True)
        )
    )
    assert spent["done"]
    assert poller.ended.wait(5)
    assert poller.why == "cancelled"
    assert poller.ended_at - poller.started_at < 2


# ---------------------------------------------------------------------------
# Per-enricher cost cap quarantines only the offender
# ---------------------------------------------------------------------------


def test_per_enricher_cost_cap_quarantines_only_offender(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expensive = ScriptedEnricher(
        manifest=manifest("expensive", max_cost_usd_per_run=0.01),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": 1})]),
    )
    cheap = ScriptedEnricher(
        manifest=manifest("cheap", writes="cheap.json"),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": 2})]),
    )

    from podcast_scraper.enrichment import resilience as res_mod

    original = res_mod.CostCapState.per_enricher_cap_exceeded

    def patched(self, enricher_id, manifest_arg):
        if enricher_id == "expensive":
            return True
        return original(self, enricher_id, manifest_arg)

    monkeypatch.setattr(res_mod.CostCapState, "per_enricher_cap_exceeded", patched)
    result = asyncio.run(
        _executor(tmp_path, _registry(expensive, cheap), _set("expensive", "cheap")).run()
    )
    assert result.per_enricher_metrics["expensive"].runs_quarantined == 1
    assert result.per_enricher_metrics["cheap"].runs_ok == 1


# ---------------------------------------------------------------------------
# Run-wide cost cap — fail_on_run_cost_cap=True cancels remaining work
# ---------------------------------------------------------------------------


def test_run_wide_cost_cap_skips_subsequent_enrichers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = ScriptedEnricher(
        manifest=manifest("first", writes="first.json"),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": 1})]),
    )
    second = ScriptedEnricher(
        manifest=manifest("second", writes="second.json"),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": 2})]),
    )

    from podcast_scraper.enrichment import resilience as res_mod

    state = {"calls": 0}

    def patched(self, max_total):
        state["calls"] += 1
        return state["calls"] >= 2

    monkeypatch.setattr(res_mod.CostCapState, "run_wide_cap_exceeded", patched)
    result = asyncio.run(
        _executor(tmp_path, _registry(first, second), _set("first", "second")).run(
            options=ExecutorOptions(max_total_cost_usd_per_run=0.50, fail_on_run_cost_cap=True)
        )
    )
    assert result.per_enricher_metrics["first"].runs_skipped == 1
    assert result.status != STATUS_OK


# ---------------------------------------------------------------------------
# Cooperative cancel — body checks ctx.cancel_event
# ---------------------------------------------------------------------------


def test_an_enricher_setting_its_own_cancel_event_does_not_cancel_the_run(tmp_path: Path) -> None:
    """``ctx.cancel_event`` is the attempt's: the run's event reaches it, never the reverse, so
    one enricher cannot cancel the nightly."""
    first = ScriptedEnricher(
        manifest=manifest("first", writes="first.json"),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": 1})]),
    )

    class CancelInjector:
        manifest = manifest("second", writes="second.json")

        async def enrich(self, *, bundle, corpus_root, all_bundles, config, ctx):
            ctx.cancel_event.set()
            return EnricherResult(status=STATUS_OK, data={"k": 2})

    result = asyncio.run(
        _executor(tmp_path, _registry(first, CancelInjector()), _set("first", "second")).run()
    )
    assert result.per_enricher_metrics["first"].runs_ok == 1
    assert result.per_enricher_metrics["second"].runs_ok == 1
    assert result.status == STATUS_OK
    _ = STATUS_QUARANTINED  # silence unused-import; quarantine path is exercised elsewhere


# ---------------------------------------------------------------------------
# JSONL audit trail — retry then success
# ---------------------------------------------------------------------------


def test_jsonl_event_trail_for_retry_then_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("podcast_scraper.enrichment.executor.compute_backoff", lambda *a, **kw: 0.0)
    enr = ScriptedEnricher(
        manifest=manifest("audit", tier=EnricherTier.EMBEDDING),
        script=Script(
            steps=[
                ScorerTimeoutError("once"),
                EnricherResult(status=STATUS_OK, data={"k": 1}),
            ]
        ),
    )
    asyncio.run(_executor(tmp_path, _registry(enr), _set("audit")).run())
    events = _read_jsonl(tmp_path / "enrichments" / "run.jsonl")
    types = {e["event_type"] for e in events}
    assert {
        "enrichment.run.started",
        "enrichment.enricher.started",
        "enrichment.enricher.retry",
        "enrichment.enricher.completed",
        "enrichment.run.completed",
    } <= types


# ---------------------------------------------------------------------------
# Status file lifecycle
# ---------------------------------------------------------------------------


def test_status_file_written_and_finalised_idle(tmp_path: Path) -> None:
    enr = ScriptedEnricher(
        manifest=manifest("status_check"),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": 1})]),
    )
    asyncio.run(_executor(tmp_path, _registry(enr), _set("status_check")).run())
    status_path = tmp_path / ".viewer" / "enrichment_status.json"
    assert status_path.is_file()
    final = json.loads(status_path.read_text(encoding="utf-8"))
    assert final.get("idle") is True or final.get("current_enricher") is None


def test_auto_disable_emits_jsonl_event_on_cross_run_threshold(
    tmp_path: Path,
) -> None:
    """Pre-seed health so the next failing run trips auto_disable. The executor
    must emit enrichment.enricher.auto_disabled to JSONL."""
    from podcast_scraper.enrichment.health import HealthRegistry

    # Deterministic tier auto-disables at 5 consecutive failed runs. Seed
    # consecutive_failures=4 so the next failure crosses the threshold.
    health = HealthRegistry(tmp_path)
    rec = health.get("flaky_det")
    rec.consecutive_failures = 4
    health.save()

    from podcast_scraper.enrichment.resilience import BadInputError

    enr = ScriptedEnricher(
        manifest=manifest("flaky_det"),
        script=Script(steps=[BadInputError("missing input")]),
    )
    result = asyncio.run(_executor(tmp_path, _registry(enr), _set("flaky_det")).run())
    assert result.per_enricher_metrics["flaky_det"].runs_failed == 1
    events = _read_jsonl(tmp_path / "enrichments" / "run.jsonl")
    auto_disabled = [e for e in events if e["event_type"] == "enrichment.enricher.auto_disabled"]
    assert len(auto_disabled) == 1
    assert auto_disabled[0]["enricher_id"] == "flaky_det"
    assert auto_disabled[0]["consecutive_failed_runs"] >= 5


def test_stall_warning_emitted_when_enricher_exceeds_expected_duration(
    tmp_path: Path,
) -> None:
    """Slow enricher whose body exceeds expected_duration_s × 1.2 emits
    enrichment.enricher.stall_warning. (Hard timeout via asyncio.wait_for
    is separately tested; this is the soft-stall path.)"""
    # expected_duration_s=1 with 1.2× watchdog factor → stall fires after
    # ~1.2s; delay_s=2 ensures the watchdog trips well before wait_for.
    # But wait_for at 1s would cut it first → make wait_for window roomy
    # by manipulating expected_duration_s vs delay timing. We instead
    # bypass wait_for cap by setting expected_duration_s=3 (timeout=3s)
    # and sleeping 0.5s while monkeypatching the watchdog's _start so
    # is_stalled() returns True deterministically.
    enr = SlowEnricher(
        manifest=manifest(
            "slow_for_stall",
            tier=EnricherTier.DETERMINISTIC,
            writes="slow_for_stall.json",
            expected_duration_s=3,
        ),
        delay_s=0.2,
    )
    # Monkeypatch HeartbeatWatchdog.is_stalled to always return True so we
    # don't need to wait real seconds in tests.
    import pytest as _pytest

    import podcast_scraper.enrichment.executor as exec_mod

    with _pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            exec_mod.HeartbeatWatchdog,
            "is_stalled",
            lambda self, factor=1.2: True,
        )
        asyncio.run(_executor(tmp_path, _registry(enr), _set("slow_for_stall")).run())
    events = _read_jsonl(tmp_path / "enrichments" / "run.jsonl")
    stalls = [e for e in events if e["event_type"] == "enrichment.enricher.stall_warning"]
    assert len(stalls) == 1
    assert stalls[0]["enricher_id"] == "slow_for_stall"


def test_executor_options_profile_is_threaded_into_run_summary(tmp_path: Path) -> None:
    """ExecutorOptions.profile must flow through to run_summary.profile so the
    operator can tell which profile preset drove the run."""
    enr = ScriptedEnricher(
        manifest=manifest("profile_check"),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": 1})]),
    )
    result = asyncio.run(
        _executor(tmp_path, _registry(enr), _set("profile_check")).run(
            options=ExecutorOptions(profile="airgapped_thin")
        )
    )
    assert result.run_summary.get("profile") == "airgapped_thin"
    # And the JSONL run.started event records the profile too.
    events = _read_jsonl(tmp_path / "enrichments" / "run.jsonl")
    started = [e for e in events if e["event_type"] == "enrichment.run.started"]
    assert started and started[0]["profile"] == "airgapped_thin"


def test_the_run_writes_its_enrichment_runs_row_with_the_file_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The executor hands the run summary it writes to ``db.enrichment_runs.record_run``, the
    row every reader of the last run reads when served from rows (database, 2026-11-30)."""
    from podcast_scraper.db import enrichment_runs

    recorded: list[dict] = []

    def _record(summary: dict) -> str:
        recorded.append(summary)
        return "written"

    monkeypatch.setattr(enrichment_runs, "record_run", _record)
    enr = ScriptedEnricher(
        manifest=manifest("row_check"),
        script=Script(steps=[EnricherResult(status=STATUS_OK, data={"k": 1})]),
    )
    result = asyncio.run(_executor(tmp_path, _registry(enr), _set("row_check")).run())
    on_disk = json.loads((tmp_path / "enrichments" / "run_summary.json").read_text("utf-8"))
    assert recorded == [result.run_summary] and recorded[0] == on_disk
