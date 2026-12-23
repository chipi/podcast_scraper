"""Unit tests for ``enrichment.executor`` — async two-phase pass + resilience.

These tests use in-process fake enrichers that conform to the
``Enricher`` protocol. The resilience scenarios (flaky / OOM /
timeout / stall) land in a later sub-commit alongside the
scorer-driven scenario fixtures; here we cover the executor's own
state machine + the integration of every chunk-1 module.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path

import pytest

from podcast_scraper.enrichment.config_schema import EnrichmentConfigurationError
from podcast_scraper.enrichment.executor import (
    EnrichmentExecutor,
    ExecutorOptions,
)
from podcast_scraper.enrichment.health import HealthRegistry
from podcast_scraper.enrichment.paths import (
    enrichment_health_path,
    enrichment_run_summary_path,
    enrichment_status_path,
)
from podcast_scraper.enrichment.protocol import (
    EnricherManifest,
    EnricherResult,
    EnricherScope,
    EnricherSet,
    EnricherTier,
    EpisodeArtifactBundle,
    RunContext,
    STATUS_OK,
    STATUS_SKIPPED,
)
from podcast_scraper.enrichment.registry import EnricherRegistry

# ---------------------------------------------------------------------------
# Fixtures + fake enrichers
# ---------------------------------------------------------------------------


def _manifest(
    eid: str,
    *,
    tier: EnricherTier = EnricherTier.DETERMINISTIC,
    scope: EnricherScope = EnricherScope.CORPUS,
    writes: str | None = None,
    requires_opt_in: bool = False,
) -> EnricherManifest:
    return EnricherManifest(
        id=eid,
        version="1.0.0",
        scope=scope,
        tier=tier,
        reads=[],
        writes=writes or f"{eid}.json",
        description="test",
        requires_opt_in=requires_opt_in,
    )


class _OkEnricher:
    def __init__(self, manifest: EnricherManifest, *, records: int = 1) -> None:
        self._manifest = manifest
        self._records = records

    @property
    def manifest(self) -> EnricherManifest:
        return self._manifest

    async def enrich(
        self,
        *,
        bundle: EpisodeArtifactBundle | None,
        corpus_root: Path,
        all_bundles,
        config: dict,
        ctx: RunContext,
    ) -> EnricherResult:
        return EnricherResult(
            status=STATUS_OK,
            data={"hello": "world"},
            records_written=self._records,
        )


class _RaiserEnricher:
    """Raises a non-retryable exception once per call."""

    def __init__(self, manifest: EnricherManifest) -> None:
        self._manifest = manifest

    @property
    def manifest(self) -> EnricherManifest:
        return self._manifest

    async def enrich(self, **_kw) -> EnricherResult:
        raise RuntimeError("boom")


class _FlakyEnricher:
    """Raises retryable errors first N times, then succeeds."""

    def __init__(self, manifest: EnricherManifest, *, fail_count: int = 2) -> None:
        self._manifest = manifest
        self._fail_count = fail_count
        self._calls = 0

    @property
    def manifest(self) -> EnricherManifest:
        return self._manifest

    async def enrich(self, **_kw) -> EnricherResult:
        self._calls += 1
        if self._calls <= self._fail_count:
            from podcast_scraper.enrichment.resilience import DependencyAccessError

            raise DependencyAccessError("transient lock")
        return EnricherResult(status=STATUS_OK, data={"x": 1}, records_written=1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_executor(
    tmp_path: Path, *, enrichers: list, enabled_ids: list[str] | None = None
) -> EnrichmentExecutor:
    registry = EnricherRegistry()
    for e in enrichers:
        registry.register(e)
    if enabled_ids is None:
        enabled_ids = [e.manifest.id for e in enrichers]
    enricher_set = EnricherSet(enabled_enrichers=enabled_ids)
    return EnrichmentExecutor(corpus_root=tmp_path, registry=registry, enricher_set=enricher_set)


# ---------------------------------------------------------------------------
# Empty configured set: a configuration FAILURE, not a successful no-op (#1648)
# ---------------------------------------------------------------------------


def test_run_with_empty_set_raises_instead_of_reporting_success(tmp_path: Path) -> None:
    """An empty EnricherSet must fail loudly (#1648).

    This test asserted the opposite until 2026-08-14, and the assertion it made was the bug:
    "no enrichers in the EnricherSet → run completes with status ok". In production the
    profile name was being dropped during Config resolution, so ``enricher_set_for_profile``
    received None and correctly returned the empty set — and this behaviour then reported
    ``status: ok`` in 3 ms. Every enrichment run in the corpus's life did that, unnoticed for
    a month, because a green run is indistinguishable from a working one.

    A run that was asked to enrich and has nothing to enrich is misconfigured. Saying so is
    the whole point.
    """
    executor = _build_executor(tmp_path, enrichers=[])
    with pytest.raises(EnrichmentConfigurationError) as excinfo:
        asyncio.run(executor.run())
    # The message must point at the cause, not just state a fact.
    assert "ZERO enrichers" in str(excinfo.value)
    assert "#1648" in str(excinfo.value)


# The complementary case — a NON-empty configured set that health gating empties — is
# covered by ``test_auto_disabled_enricher_does_not_run`` below: it must still complete,
# because the circuit breaker reaching that state is by design, not misconfiguration.


def test_run_writes_idle_status_after_completion(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path, enrichers=[_OkEnricher(_manifest("x"))])
    asyncio.run(executor.run())
    payload = json.loads(enrichment_status_path(tmp_path).read_text())
    assert payload["current_enricher"] is None
    assert payload["queue"] == []


def test_run_writes_run_summary_file(tmp_path: Path) -> None:
    # A real enricher, not an empty set: an empty CONFIGURED set now raises (#1648), and this
    # test is about the summary FILE, not about the no-op path.
    executor = _build_executor(tmp_path, enrichers=[_OkEnricher(_manifest("x"))])
    asyncio.run(executor.run())
    payload = json.loads(enrichment_run_summary_path(tmp_path).read_text())
    assert payload["status"] == STATUS_OK
    assert "per_enricher" in payload


def test_run_emits_run_started_and_completed_jsonl(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path, enrichers=[_OkEnricher(_manifest("x"))])
    asyncio.run(executor.run())
    jsonl = tmp_path / "enrichments" / "run.jsonl"
    assert jsonl.is_file()
    events = [json.loads(line) for line in jsonl.read_text().strip().splitlines()]
    types = [e["event_type"] for e in events]
    assert "enrichment.run.started" in types
    assert "enrichment.run.completed" in types


# ---------------------------------------------------------------------------
# Single deterministic ok enricher (corpus scope)
# ---------------------------------------------------------------------------


def test_run_single_ok_enricher_writes_envelope(tmp_path: Path) -> None:
    enricher = _OkEnricher(_manifest("topic_cooccurrence_corpus"), records=5)
    executor = _build_executor(tmp_path, enrichers=[enricher])
    result = asyncio.run(executor.run())
    assert result.status == STATUS_OK
    # Output envelope was written.
    out_path = tmp_path / "enrichments" / "topic_cooccurrence_corpus.json"
    assert out_path.is_file()
    envelope = json.loads(out_path.read_text())
    assert envelope["derived"] is True
    assert envelope["status"] == STATUS_OK
    assert envelope["data"] == {"hello": "world"}
    assert envelope["enricher_id"] == "topic_cooccurrence_corpus"


def test_run_updates_per_enricher_metrics(tmp_path: Path) -> None:
    enricher = _OkEnricher(_manifest("x"), records=2)
    executor = _build_executor(tmp_path, enrichers=[enricher])
    result = asyncio.run(executor.run())
    m = result.per_enricher_metrics["x"]
    assert m.runs_total == 1
    assert m.runs_ok == 1
    assert m.output_records_total == 2
    assert m.last_run_status == STATUS_OK


def test_run_persists_health_after_run(tmp_path: Path) -> None:
    enricher = _OkEnricher(_manifest("x"))
    executor = _build_executor(tmp_path, enrichers=[enricher])
    asyncio.run(executor.run())
    health_payload = json.loads(enrichment_health_path(tmp_path).read_text())
    assert "x" in health_payload["enrichers"]
    assert health_payload["enrichers"]["x"]["last_status"] == STATUS_OK
    assert health_payload["enrichers"]["x"]["consecutive_failures"] == 0


# ---------------------------------------------------------------------------
# Episode-scope phase
# ---------------------------------------------------------------------------


def _bundle(tmp_path: Path, stem: str = "0001 - ep") -> EpisodeArtifactBundle:
    md = tmp_path / "metadata" / f"{stem}.metadata.json"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("{}", encoding="utf-8")
    return EpisodeArtifactBundle(
        metadata_path=md,
        gi_path=None,
        kg_path=None,
        bridge_path=None,
        episode_id="guid",
        stem=stem,
    )


def test_run_episode_scope_enricher_writes_per_episode_envelopes(
    tmp_path: Path,
) -> None:
    enricher = _OkEnricher(_manifest("episode_x", scope=EnricherScope.EPISODE, writes="ep.json"))
    executor = _build_executor(tmp_path, enrichers=[enricher])
    bundles = [_bundle(tmp_path, stem="0001 - ep"), _bundle(tmp_path, stem="0002 - ep")]
    result = asyncio.run(executor.run(episode_bundles=bundles))
    assert result.status == STATUS_OK
    # Both episode envelopes written.
    out1 = tmp_path / "metadata" / "enrichments" / "0001 - ep.ep.json"
    out2 = tmp_path / "metadata" / "enrichments" / "0002 - ep.ep.json"
    assert out1.is_file()
    assert out2.is_file()
    # Both runs counted on the same EnrichmentMetrics record.
    assert result.per_enricher_metrics["episode_x"].runs_total == 2


def test_corpus_only_skips_episode_scope_phase(tmp_path: Path) -> None:
    ep_enricher = _OkEnricher(_manifest("ep", scope=EnricherScope.EPISODE, writes="ep.json"))
    corpus_enricher = _OkEnricher(_manifest("corpus", scope=EnricherScope.CORPUS))
    executor = _build_executor(tmp_path, enrichers=[ep_enricher, corpus_enricher])
    bundles = [_bundle(tmp_path)]
    result = asyncio.run(
        executor.run(
            episode_bundles=bundles,
            options=ExecutorOptions(corpus_only=True),
        )
    )
    # Episode enricher never ran.
    assert result.per_enricher_metrics["ep"].runs_total == 0
    # Corpus enricher did run.
    assert result.per_enricher_metrics["corpus"].runs_total == 1


# ---------------------------------------------------------------------------
# Filters: --only / --skip
# ---------------------------------------------------------------------------


def test_only_filter_includes_only_named_enrichers(tmp_path: Path) -> None:
    a = _OkEnricher(_manifest("a"))
    b = _OkEnricher(_manifest("b"))
    executor = _build_executor(tmp_path, enrichers=[a, b])
    result = asyncio.run(executor.run(options=ExecutorOptions(only=["a"])))
    assert result.per_enricher_metrics["a"].runs_total == 1
    assert "b" not in result.per_enricher_metrics


def test_skip_filter_excludes_named_enrichers(tmp_path: Path) -> None:
    a = _OkEnricher(_manifest("a"))
    b = _OkEnricher(_manifest("b"))
    executor = _build_executor(tmp_path, enrichers=[a, b])
    result = asyncio.run(executor.run(options=ExecutorOptions(skip=["a"])))
    assert "a" not in result.per_enricher_metrics
    assert result.per_enricher_metrics["b"].runs_total == 1


# ---------------------------------------------------------------------------
# Health gating
# ---------------------------------------------------------------------------


def test_auto_disabled_enricher_does_not_run(tmp_path: Path) -> None:
    enricher = _OkEnricher(_manifest("x"))
    # Pre-populate health with auto_disabled.
    health = HealthRegistry(tmp_path)
    h = health.get("x")
    h.auto_disabled = True
    h.auto_disabled_reason = "previous test forced disable"
    health.save()

    executor = _build_executor(tmp_path, enrichers=[enricher])
    result = asyncio.run(executor.run())
    # Enricher never ran — it was filtered out of the active set.
    assert "x" not in result.per_enricher_metrics


# ---------------------------------------------------------------------------
# Resilience: non-retryable failure → status: failed
# ---------------------------------------------------------------------------


def test_non_retryable_failure_records_failed_outcome(tmp_path: Path) -> None:
    enricher = _RaiserEnricher(_manifest("raiser"))
    executor = _build_executor(tmp_path, enrichers=[enricher])
    result = asyncio.run(executor.run())
    m = result.per_enricher_metrics["raiser"]
    assert m.runs_failed == 1
    assert m.last_run_status == "failed"
    # Run-level status reflects the failed enricher.
    assert result.status == "failed"


def test_non_retryable_failure_pushes_error_sample(tmp_path: Path) -> None:
    enricher = _RaiserEnricher(_manifest("raiser"))
    executor = _build_executor(tmp_path, enrichers=[enricher])
    result = asyncio.run(executor.run())
    samples = result.per_enricher_metrics["raiser"].error_samples
    assert len(samples) == 1
    assert samples[0]["error_class"] == "RuntimeError"


# ---------------------------------------------------------------------------
# Resilience: retryable + recovers
# ---------------------------------------------------------------------------


def test_flaky_enricher_recovers_via_retry(tmp_path: Path) -> None:
    """Two retryable failures then success — only on a tier that allows retries.

    Deterministic tier has max_retries=0. We use EMBEDDING tier (max 3
    retries) so the retry path executes.
    """
    enricher = _FlakyEnricher(_manifest("flaky", tier=EnricherTier.EMBEDDING), fail_count=2)
    executor = _build_executor(tmp_path, enrichers=[enricher])
    result = asyncio.run(executor.run())
    m = result.per_enricher_metrics["flaky"]
    assert m.runs_ok == 1
    assert m.last_run_status == STATUS_OK


# ---------------------------------------------------------------------------
# run_skipped path
# ---------------------------------------------------------------------------


def test_run_skipped_emits_event_and_returns_skipped_result(tmp_path: Path) -> None:
    executor = _build_executor(tmp_path, enrichers=[])
    result = asyncio.run(executor.run_skipped(reason="core_pipeline_failed"))
    assert result.status == STATUS_SKIPPED
    jsonl = tmp_path / "enrichments" / "run.jsonl"
    events = [json.loads(line) for line in jsonl.read_text().strip().splitlines()]
    assert events[-1]["event_type"] == "enrichment.run.skipped"
    assert events[-1]["reason"] == "core_pipeline_failed"


# ---------------------------------------------------------------------------
# Hard timeout
# ---------------------------------------------------------------------------


class _SlowEnricher:
    """Sleeps longer than the timeout — triggers the hard-timeout branch."""

    def __init__(self, manifest: EnricherManifest, *, sleep_s: float = 2.0) -> None:
        self._manifest = manifest
        self._sleep_s = sleep_s

    @property
    def manifest(self) -> EnricherManifest:
        return self._manifest

    async def enrich(self, **_kw) -> EnricherResult:
        await asyncio.sleep(self._sleep_s)
        return EnricherResult(status=STATUS_OK, data={})


def test_hard_timeout_marks_status_timeout(tmp_path: Path) -> None:
    """Hard timeout via expected_duration_s on the manifest."""

    enricher = _SlowEnricher(
        EnricherManifest(
            id="slow",
            version="1.0.0",
            scope=EnricherScope.CORPUS,
            tier=EnricherTier.DETERMINISTIC,
            reads=[],
            writes="slow.json",
            description="x",
            expected_duration_s=1,  # 1 second hard timeout
        ),
        sleep_s=3.0,
    )
    executor = _build_executor(tmp_path, enrichers=[enricher])
    result = asyncio.run(executor.run())
    m = result.per_enricher_metrics["slow"]
    assert m.runs_timeout == 1
    assert m.last_run_status == "timeout"


def test_a_slow_envelope_write_does_not_time_out_a_co_running_enricher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The envelope's write fsyncs, and on the event loop a slow fsync held every co-running
    enricher's ``wait_for`` past its deadline: Common CI 2026-12-21 (jobs 156727702200 and
    156775153667) reported insight_density and insight_sentiment "hard timeout (5s)" while the
    loop sat 4.5 s and 8.4 s in ``write_json_atomic``. Their bodies run on a worker thread
    (``sync_enricher``): one that finished during the block still woke its task after the expired
    deadline's callback. Here one enricher's write blocks 1.5 s while another's, with a 1 s
    deadline, runs its short body; that one must not be reported a timeout."""
    import threading
    import time

    from podcast_scraper.enrichment import executor as executor_mod
    from podcast_scraper.enrichment.protocol import sync_enricher

    real_write = executor_mod.write_json_atomic
    started, writing = threading.Event(), threading.Event()

    def slow_write(path, payload, **kwargs):
        if Path(path).name.endswith("writer.json"):
            writing.set()
            time.sleep(1.5)
        return real_write(path, payload, **kwargs)

    monkeypatch.setattr(executor_mod, "write_json_atomic", slow_write)

    class _WriterEnricher(_OkEnricher):
        async def enrich(self, **kw) -> EnricherResult:
            # Its write starts once the other's deadline runs.
            while not started.is_set():
                await asyncio.sleep(0.01)
            return await super().enrich(**kw)

    writer = _WriterEnricher(_manifest("writer", scope=EnricherScope.EPISODE, writes="writer.json"))

    class _ThreadBodyEnricher:
        manifest = EnricherManifest(
            id="waiting",
            version="1.0.0",
            scope=EnricherScope.EPISODE,
            tier=EnricherTier.DETERMINISTIC,
            reads=[],
            writes="waiting.json",
            description="x",
            expected_duration_s=1,
        )

        @staticmethod
        def _body(**_kw: object) -> dict:
            # Done while the write holds the loop, as the CI runs were.
            started.set()
            writing.wait(timeout=10)
            return {"rows": [1]}

        async def enrich(self, **kw: object) -> EnricherResult:
            return await sync_enricher(self._body)(**kw)

    executor = _build_executor(tmp_path, enrichers=[_ThreadBodyEnricher(), writer])
    result = asyncio.run(executor.run(episode_bundles=[_bundle(tmp_path)]))
    assert result.per_enricher_metrics["waiting"].runs_timeout == 0
    assert result.status == STATUS_OK


# ---------------------------------------------------------------------------
# Cancellation via cancel_event (cooperative)
# ---------------------------------------------------------------------------


class _CancelObservingEnricher:
    """Returns cancelled when the cancel_event fires."""

    def __init__(self, manifest: EnricherManifest, *, set_cancel: bool = True) -> None:
        self._manifest = manifest
        self._set_cancel = set_cancel

    @property
    def manifest(self) -> EnricherManifest:
        return self._manifest

    async def enrich(self, *, ctx: RunContext, **_kw) -> EnricherResult:
        if self._set_cancel:
            ctx.cancel_event.set()
        return EnricherResult(
            status="cancelled",
            error="cancel_requested",
            records_written=0,
        )


def test_enricher_marking_cancelled_flips_run_status(tmp_path: Path) -> None:
    """When the enricher sets cancel_event AND returns cancelled, run flips."""
    enricher = _CancelObservingEnricher(_manifest("c"))
    executor = _build_executor(tmp_path, enrichers=[enricher])
    result = asyncio.run(executor.run())
    assert result.status == "cancelled"


def test_a_cancelled_run_stops_before_the_next_bundle(tmp_path: Path) -> None:
    """A cancel of the run task (Ctrl-C, a stopped job) while an episode enricher's body runs on
    the first of three bundles: the attempt loop turned the CancelledError into a cancelled
    result, so the enricher went on to bundles 2 and 3 and wrote their envelopes before
    ``run()`` raised (batch 4 item 61)."""
    entered = asyncio.Event()

    class _Sleeper(_OkEnricher):
        async def enrich(self, **kw) -> EnricherResult:
            entered.set()
            await asyncio.sleep(0.5)
            return await super().enrich(**kw)

    enricher = _Sleeper(_manifest("sleeper", scope=EnricherScope.EPISODE, writes="sleeper.json"))
    executor = _build_executor(tmp_path, enrichers=[enricher])
    bundles = [_bundle(tmp_path, stem=f"000{i} - ep") for i in (1, 2, 3)]

    async def cancel_during_the_first_body() -> None:
        task = asyncio.ensure_future(executor.run(episode_bundles=bundles))
        await entered.wait()
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cancel_during_the_first_body())
    assert sorted(p.name for p in tmp_path.rglob("*.sleeper.json")) == []


def test_an_envelope_that_lands_after_its_run_is_cancelled_is_published_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel of the run task while an envelope write runs on its worker thread: the thread
    finishes and the file lands, but the run never publishes it. The next run reads the file as
    current (its GI is unchanged) and skips the episode, so unless it publishes anyway, the rows
    keep the build from before that file (batch 4 item 53)."""
    import threading

    from podcast_scraper.db import enrichment_rows
    from podcast_scraper.enrichment import executor as executor_module

    monkeypatch.setattr(executor_module, "corpus_served_from_rows", lambda: False)
    monkeypatch.setattr(executor_module, "pipeline_is_configured", lambda: True)
    published: list[str] = []

    def record(_root: Path, enricher_id: str, **_kw) -> str:
        published.append(enricher_id)
        return "published"

    monkeypatch.setattr(enrichment_rows, "publish_after_run", record)
    real_write = executor_module.write_json_atomic
    writing, release = threading.Event(), threading.Event()

    def held_write(*a, **kw) -> None:
        writing.set()
        release.wait(5)
        real_write(*a, **kw)

    monkeypatch.setattr(executor_module, "write_json_atomic", held_write)
    enricher = _OkEnricher(_manifest("writer", scope=EnricherScope.EPISODE, writes="writer.json"))
    gi = tmp_path / "metadata" / "0001 - ep.gi.json"
    gi.parent.mkdir(parents=True, exist_ok=True)
    gi.write_text('{"nodes": []}', encoding="utf-8")
    bundles = [dataclasses.replace(_bundle(tmp_path), gi_path=gi)]

    async def cancel_during_the_write() -> None:
        task = asyncio.ensure_future(
            _build_executor(tmp_path, enrichers=[enricher]).run(episode_bundles=bundles)
        )
        while not writing.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        release.set()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(cancel_during_the_write())
    landed = tmp_path / "metadata" / "enrichments" / "0001 - ep.writer.json"
    for _ in range(500):
        if landed.is_file():
            break
        threading.Event().wait(0.01)
    assert landed.is_file() and published == []
    assert enrichment_rows.pending(tmp_path) == {"writer"}
    monkeypatch.setattr(executor_module, "write_json_atomic", real_write)
    asyncio.run(_build_executor(tmp_path, enrichers=[enricher]).run(episode_bundles=bundles))
    assert published == ["writer"]


def test_without_a_pipeline_database_an_envelope_write_marks_nothing_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No publish could clear the mark, so none is written (batch 4 item 53)."""
    from podcast_scraper.db import enrichment_rows
    from podcast_scraper.enrichment import executor as executor_module

    monkeypatch.setattr(executor_module, "corpus_served_from_rows", lambda: False)
    monkeypatch.setattr(executor_module, "pipeline_is_configured", lambda: False)
    enricher = _OkEnricher(_manifest("writer", scope=EnricherScope.EPISODE, writes="writer.json"))
    asyncio.run(
        _build_executor(tmp_path, enrichers=[enricher]).run(episode_bundles=[_bundle(tmp_path)])
    )
    assert (tmp_path / "metadata" / "enrichments" / "0001 - ep.writer.json").is_file()
    assert not enrichment_rows.pending_path(tmp_path).exists()


def test_operator_config_expected_duration_overrides_manifest(tmp_path: Path) -> None:
    """2026-08-24 audit: per-enricher ``expected_duration_s`` in operator YAML was INERT.

    The schema documented it as "hard timeout for the enricher's whole run" and prod
    config carried it, but the executor read only the manifest constant — raising a cap
    required a code change + image rebuild. The operator value now wins when positive.
    """
    enricher = _SlowEnricher(
        EnricherManifest(
            id="slow_cfg",
            version="1.0.0",
            scope=EnricherScope.CORPUS,
            tier=EnricherTier.DETERMINISTIC,
            reads=[],
            writes="slow_cfg.json",
            description="x",
            expected_duration_s=1,  # manifest says 1s — config must override to 5s
        ),
        sleep_s=2.0,
    )
    registry = EnricherRegistry()
    registry.register(enricher)
    enricher_set = EnricherSet(
        enabled_enrichers=["slow_cfg"],
        per_enricher_config={"slow_cfg": {"expected_duration_s": 5}},
    )
    executor = EnrichmentExecutor(
        corpus_root=tmp_path, registry=registry, enricher_set=enricher_set
    )
    result = asyncio.run(executor.run())
    m = result.per_enricher_metrics["slow_cfg"]
    assert m.runs_timeout == 0
    assert m.last_run_status == "ok"


def test_bogus_config_expected_duration_falls_back_to_manifest(tmp_path: Path) -> None:
    """Non-positive / non-numeric operator values must not disable the cap."""
    enricher = _SlowEnricher(
        EnricherManifest(
            id="slow_bogus",
            version="1.0.0",
            scope=EnricherScope.CORPUS,
            tier=EnricherTier.DETERMINISTIC,
            reads=[],
            writes="slow_bogus.json",
            description="x",
            expected_duration_s=1,
        ),
        sleep_s=3.0,
    )
    registry = EnricherRegistry()
    registry.register(enricher)
    enricher_set = EnricherSet(
        enabled_enrichers=["slow_bogus"],
        per_enricher_config={"slow_bogus": {"expected_duration_s": "huge"}},
    )
    executor = EnrichmentExecutor(
        corpus_root=tmp_path, registry=registry, enricher_set=enricher_set
    )
    result = asyncio.run(executor.run())
    m = result.per_enricher_metrics["slow_bogus"]
    assert m.runs_timeout == 1


# ---------------------------------------------------------------------------
# Shows in review (RFC-138 §4): every served episode is enriched, the aggregates are public-only
# ---------------------------------------------------------------------------


class _Recorder(_OkEnricher):
    def __init__(self, manifest: EnricherManifest) -> None:
        super().__init__(manifest)
        self.bundles: list[str] = []
        self.all_bundles: list[list[str]] = []

    async def enrich(self, *, bundle, corpus_root, all_bundles, config, ctx) -> EnricherResult:
        if bundle is not None:
            self.bundles.append(bundle.stem)
        if all_bundles is not None:
            self.all_bundles.append(sorted(b.stem for b in all_bundles))
        return await super().enrich(
            bundle=bundle, corpus_root=corpus_root, all_bundles=all_bundles, config=config, ctx=ctx
        )


def _in_review(tmp_path: Path, stem: str) -> EpisodeArtifactBundle:
    from dataclasses import replace

    return replace(_bundle(tmp_path, stem=stem), audience="review")


@pytest.mark.parametrize("scope", [EnricherScope.CORPUS, EnricherScope.ENTITY])
def test_a_review_episode_is_enriched_but_feeds_no_aggregate(
    tmp_path: Path, scope: EnricherScope
) -> None:
    episode = _Recorder(_manifest("ep", scope=EnricherScope.EPISODE, writes="ep.json"))
    aggregate = _Recorder(_manifest("agg", scope=scope))
    executor = _build_executor(tmp_path, enrichers=[episode, aggregate])
    bundles = [_bundle(tmp_path, stem="0001 - public"), _in_review(tmp_path, "0002 - review")]
    result = asyncio.run(executor.run(episode_bundles=bundles))
    assert result.status == STATUS_OK
    assert sorted(episode.bundles) == ["0001 - public", "0002 - review"]
    assert aggregate.all_bundles == [["0001 - public"]]


def test_a_bundle_read_from_files_is_public() -> None:
    """Files mode has no audience column; every bundle it finds is public, as today."""
    bundle = EpisodeArtifactBundle(
        metadata_path=Path("m.metadata.json"),
        gi_path=None,
        kg_path=None,
        bridge_path=None,
        episode_id="guid",
        stem="m",
    )
    assert bundle.audience == "public"
