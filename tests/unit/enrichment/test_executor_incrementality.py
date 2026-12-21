"""End-to-end incrementality through the executor (#1649).

``test_staleness.py`` covers the decision function. This file covers the thing that actually
matters: that the executor *acts* on it, and — more importantly — that an upstream repair is
not silently skipped.

The failure being guarded against is subtle and expensive. Key staleness on
``enricher_version``/``schema_version`` alone (the fields already persisted, so the obvious
choice) and the corpus repair in #1655 becomes a no-op: GI is rewritten with correct speakers,
enrichment re-runs, every episode reads "unchanged at the same version", 678 skipped, green
run, nothing repaired. Same shape as the bug being repaired — a signal reporting on the
machinery instead of the work.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import threading
import time
from pathlib import Path

import pytest

from podcast_scraper.enrichment.executor import (
    EnrichmentExecutor,
    ExecutorOptions,
)
from podcast_scraper.enrichment.paths import episode_enrichment_path
from podcast_scraper.enrichment.protocol import (
    EnricherManifest,
    EnricherResult,
    EnricherScope,
    EnricherSet,
    EnricherTier,
    EpisodeArtifactBundle,
)
from podcast_scraper.enrichment.registry import EnricherRegistry

pytestmark = [pytest.mark.unit]

STATUS_OK = "ok"


class _CountingEnricher:
    """Episode-scope enricher that records how many episodes it was asked to process."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._manifest = EnricherManifest(
            id="counter",
            version="1.0.0",
            scope=EnricherScope.EPISODE,
            tier=EnricherTier.DETERMINISTIC,
            reads=[],
            writes="counter.json",
            description="counts how many episodes it was asked to process",
        )

    @property
    def manifest(self) -> EnricherManifest:
        return self._manifest

    async def enrich(self, *, bundle, corpus_root, all_bundles, config, ctx) -> EnricherResult:
        self.calls.append(bundle.stem if bundle else "corpus")
        return EnricherResult(status=STATUS_OK, data={"n": 1}, records_written=1)


def _make_episode(corpus_root: Path, stem: str, *, insights: int = 2) -> EpisodeArtifactBundle:
    meta_dir = corpus_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = meta_dir / f"{stem}.metadata.json"
    metadata_path.write_text(json.dumps({"episode": {"episode_id": stem}}), encoding="utf-8")
    gi_path = meta_dir / f"{stem}.gi.json"
    gi_path.write_text(
        json.dumps({"nodes": [{"type": "Insight", "id": f"i{n}"} for n in range(insights)]}),
        encoding="utf-8",
    )
    return EpisodeArtifactBundle(
        metadata_path=metadata_path,
        gi_path=gi_path,
        kg_path=None,
        bridge_path=None,
        episode_id=stem,
        stem=stem,
    )


def _executor(corpus_root: Path, enricher: _CountingEnricher) -> EnrichmentExecutor:
    registry = EnricherRegistry()
    registry.register(enricher)
    return EnrichmentExecutor(
        corpus_root=corpus_root,
        registry=registry,
        enricher_set=EnricherSet(enabled_enrichers=["counter"]),
    )


def _run(executor: EnrichmentExecutor, bundles, **opts):
    return asyncio.run(executor.run(episode_bundles=bundles, options=ExecutorOptions(**opts)))


def _full_docs_of_the_stubs(item_ids):
    """``rows_inputs.full_docs`` through a test's stubbed ``gi_doc``/``kg_doc``, read at call."""
    from podcast_scraper.enrichment import rows_inputs

    return {i: (rows_inputs.gi_doc(i), rows_inputs.kg_doc(i)) for i in item_ids}


class TestIncrementality:
    def test_first_run_enriches_every_episode(self, tmp_path: Path) -> None:
        bundles = [_make_episode(tmp_path, f"000{i} - ep") for i in range(3)]
        enricher = _CountingEnricher()
        _run(_executor(tmp_path, enricher), bundles)
        assert len(enricher.calls) == 3

    def test_second_run_with_no_changes_does_no_work(self, tmp_path: Path) -> None:
        """The whole point: a 16-episode ingest must not trigger a 678-episode pass."""
        bundles = [_make_episode(tmp_path, f"000{i} - ep") for i in range(3)]
        first = _CountingEnricher()
        _run(_executor(tmp_path, first), bundles)
        assert len(first.calls) == 3

        second = _CountingEnricher()
        _run(_executor(tmp_path, second), bundles)
        assert second.calls == [], "unchanged episodes were re-enriched"

    def test_an_upstream_gi_change_re_enriches_only_that_episode(self, tmp_path: Path) -> None:
        """THE test for #1649 — the corpus repair must not be silently skipped.

        The enricher version is deliberately unchanged between runs, exactly as it will be
        during the #1655 repair. Only the episode whose GI was rewritten may re-run.
        """
        bundles = [_make_episode(tmp_path, f"000{i} - ep") for i in range(3)]
        _run(_executor(tmp_path, _CountingEnricher()), bundles)

        # Upstream repair rewrites ONE episode's GI with named speakers.
        repaired = bundles[1]
        assert repaired.gi_path is not None
        repaired.gi_path.write_text(
            json.dumps({"nodes": [{"type": "Insight", "properties": {"speaker": "Simon Last"}}]}),
            encoding="utf-8",
        )

        second = _CountingEnricher()
        _run(_executor(tmp_path, second), bundles)
        assert second.calls == [repaired.stem]

    def test_force_re_enriches_everything(self, tmp_path: Path) -> None:
        bundles = [_make_episode(tmp_path, f"000{i} - ep") for i in range(3)]
        _run(_executor(tmp_path, _CountingEnricher()), bundles)

        forced = _CountingEnricher()
        _run(_executor(tmp_path, forced), bundles, force=True)
        assert len(forced.calls) == 3

    def test_rewriting_gi_with_identical_bytes_is_not_a_change(self, tmp_path: Path) -> None:
        """The pipeline rewrites identical files routinely; that must not defeat the skip."""
        bundles = [_make_episode(tmp_path, "0001 - ep")]
        _run(_executor(tmp_path, _CountingEnricher()), bundles)

        gi = bundles[0].gi_path
        assert gi is not None
        gi.write_text(gi.read_text(encoding="utf-8"), encoding="utf-8")

        second = _CountingEnricher()
        _run(_executor(tmp_path, second), bundles)
        assert second.calls == []

    def test_the_fingerprint_is_persisted_next_to_the_output(self, tmp_path: Path) -> None:
        """Without this the next run has nothing to compare and incrementality never engages."""
        bundles = [_make_episode(tmp_path, "0001 - ep")]
        enricher = _CountingEnricher()
        _run(_executor(tmp_path, enricher), bundles)

        written = json.loads(
            episode_enrichment_path(bundles[0], "counter.json").read_text(encoding="utf-8")
        )
        assert written.get("input_fingerprint")


class _CorpusIncrementalEnricher:
    """Corpus-scope enricher that records which path (full vs incremental) ran, and the delta."""

    def __init__(self) -> None:
        self.full_calls = 0
        self.incremental_deltas: list = []
        self._manifest = EnricherManifest(
            id="corpus_inc",
            version="1.0.0",
            scope=EnricherScope.CORPUS,
            tier=EnricherTier.DETERMINISTIC,
            reads=[".gi.json"],
            writes="corpus_inc.json",
            description="records full vs incremental dispatch",
            supports_incremental=True,
        )

    @property
    def manifest(self) -> EnricherManifest:
        return self._manifest

    async def enrich(self, *, bundle, corpus_root, all_bundles, config, ctx) -> EnricherResult:
        self.full_calls += 1
        return EnricherResult(status=STATUS_OK, data={"mode": "full"}, records_written=1)

    async def enrich_incremental(
        self, *, delta, prior_output, corpus_root, config, ctx
    ) -> EnricherResult:
        self.incremental_deltas.append(delta)
        return EnricherResult(status=STATUS_OK, data={"mode": "incremental"}, records_written=1)


def _corpus_executor(corpus_root: Path, enricher) -> EnrichmentExecutor:
    registry = EnricherRegistry()
    registry.register(enricher)
    return EnrichmentExecutor(
        corpus_root=corpus_root,
        registry=registry,
        enricher_set=EnricherSet(enabled_enrichers=["corpus_inc"]),
    )


class TestCorpusIncrementalDispatch:
    """RFC-118: the executor dispatches full vs enrich_incremental off the per-enricher cursor."""

    def test_first_run_is_full_and_establishes_the_cursor(self, tmp_path: Path) -> None:
        bundles = [_make_episode(tmp_path, f"000{i} - ep") for i in range(3)]
        enricher = _CorpusIncrementalEnricher()
        _run(_corpus_executor(tmp_path, enricher), bundles)
        assert enricher.full_calls == 1 and enricher.incremental_deltas == []
        assert (tmp_path / "enrichments" / "corpus_inc.delta_cursor.json").is_file()

    def test_second_run_gets_a_delta_scoped_to_the_change(self, tmp_path: Path) -> None:
        bundles = [_make_episode(tmp_path, f"000{i} - ep") for i in range(3)]
        enricher = _CorpusIncrementalEnricher()
        _run(_corpus_executor(tmp_path, enricher), bundles)

        changed = bundles[1]
        assert changed.gi_path is not None
        changed.gi_path.write_text(json.dumps({"nodes": [{"id": "rewritten"}]}), encoding="utf-8")

        second = _CorpusIncrementalEnricher()
        _run(_corpus_executor(tmp_path, second), bundles)
        assert second.full_calls == 0
        assert len(second.incremental_deltas) == 1
        assert second.incremental_deltas[0].changed_ids == {changed.episode_id}

    def test_force_runs_full_despite_a_cursor(self, tmp_path: Path) -> None:
        bundles = [_make_episode(tmp_path, "0001 - ep")]
        _run(_corpus_executor(tmp_path, _CorpusIncrementalEnricher()), bundles)

        forced = _CorpusIncrementalEnricher()
        _run(_corpus_executor(tmp_path, forced), bundles, force=True)
        assert forced.full_calls == 1 and forced.incremental_deltas == []

    def test_enricher_version_bump_invalidates_the_cursor(self, tmp_path: Path) -> None:
        bundles = [_make_episode(tmp_path, "0001 - ep")]
        _run(_corpus_executor(tmp_path, _CorpusIncrementalEnricher()), bundles)

        bumped = _CorpusIncrementalEnricher()
        bumped._manifest = EnricherManifest(
            id="corpus_inc",
            version="2.0.0",
            scope=EnricherScope.CORPUS,
            tier=EnricherTier.DETERMINISTIC,
            reads=[".gi.json"],
            writes="corpus_inc.json",
            description="records full vs incremental dispatch",
            supports_incremental=True,
        )
        _run(_corpus_executor(tmp_path, bumped), bundles)
        assert bumped.full_calls == 1 and bumped.incremental_deltas == []

    def test_failed_run_does_not_advance_the_cursor(self, tmp_path: Path) -> None:
        bundles = [_make_episode(tmp_path, "0001 - ep")]
        _run(_corpus_executor(tmp_path, _CorpusIncrementalEnricher()), bundles)
        cursor = tmp_path / "enrichments" / "corpus_inc.delta_cursor.json"
        before = cursor.read_text(encoding="utf-8")

        assert bundles[0].gi_path is not None
        bundles[0].gi_path.write_text(json.dumps({"nodes": [{"id": "v2"}]}), encoding="utf-8")

        failing = _CorpusIncrementalEnricher()

        async def _fail(**kwargs):
            return EnricherResult(status="failed", error="boom")

        failing.enrich_incremental = _fail  # type: ignore[method-assign]
        _run(_corpus_executor(tmp_path, failing), bundles)
        assert cursor.read_text(encoding="utf-8") == before, "cursor advanced on failure"

        # The next run therefore still sees the change and re-derives it.
        recovering = _CorpusIncrementalEnricher()
        _run(_corpus_executor(tmp_path, recovering), bundles)
        assert len(recovering.incremental_deltas) == 1
        assert recovering.incremental_deltas[0].changed_ids == {bundles[0].episode_id}

    def test_a_dry_run_counts_what_the_dispatch_would_redo_and_runs_nothing(
        self, tmp_path: Path
    ) -> None:
        """``podcast enrich --dry-run`` (rehearsal step 8b): no cursor is a full pass over every
        bundle; after a run, nothing; after a change, the changed episode only."""
        bundles = [_make_episode(tmp_path, f"000{i} - ep") for i in range(3)]
        idle = _CorpusIncrementalEnricher()

        def counts() -> list[tuple[int | None, dict[str, int], list[str]]]:
            return [
                (c.stale, c.reasons, c.stale_items)
                for c in _corpus_executor(tmp_path, idle).staleness(episode_bundles=bundles)
            ]

        assert counts() == [(3, {"full_pass": 3}, [])]
        _run(_corpus_executor(tmp_path, _CorpusIncrementalEnricher()), bundles)
        assert counts() == [(0, {}, [])]
        assert bundles[1].gi_path is not None
        bundles[1].gi_path.write_text(json.dumps({"nodes": [{"id": "v2"}]}), encoding="utf-8")
        assert counts() == [(1, {"changed": 1}, [bundles[1].episode_id])]
        assert idle.full_calls == 0 and idle.incremental_deltas == []


class _LoopThreadRecorder(_CorpusIncrementalEnricher):
    """Records the event loop's thread from inside its own coroutine."""

    def __init__(self) -> None:
        super().__init__()
        self.loop_thread: int | None = None

    async def enrich(self, *, bundle, corpus_root, all_bundles, config, ctx) -> EnricherResult:
        self.loop_thread = threading.get_ident()
        return await super().enrich(
            bundle=bundle, corpus_root=corpus_root, all_bundles=all_bundles, config=config, ctx=ctx
        )

    async def enrich_incremental(
        self, *, delta, prior_output, corpus_root, config, ctx
    ) -> EnricherResult:
        self.loop_thread = threading.get_ident()
        return await super().enrich_incremental(
            delta=delta, prior_output=prior_output, corpus_root=corpus_root, config=config, ctx=ctx
        )


class TestNoCorpusWalkOnTheLoop:
    """Row 42 on r7c14 (2026-12-04): person_web's and org_web's delta fingerprints, a walk over
    every episode, ran on the event loop thread for minutes; four corpus enrichers whose threads
    had finished could not return until the loop was free, after their 300 s hard timeout. Every
    fingerprint pass runs on a worker thread."""

    def _fingerprint_threads(self, monkeypatch: pytest.MonkeyPatch) -> list[int]:
        import podcast_scraper.enrichment.executor as executor_module

        threads: list[int] = []
        real = executor_module.fingerprint_bundles

        def recording(bundles, *a, **kw):
            threads.append(threading.get_ident())
            return real(bundles, *a, **kw)

        monkeypatch.setattr(executor_module, "fingerprint_bundles", recording)
        return threads

    def test_the_full_pass_cursor_and_the_delta_are_fingerprinted_off_the_loop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bundles = [_make_episode(tmp_path, f"000{i} - ep") for i in range(3)]
        threads = self._fingerprint_threads(monkeypatch)
        full = _LoopThreadRecorder()
        _run(_corpus_executor(tmp_path, full), bundles)
        delta = _LoopThreadRecorder()
        _run(_corpus_executor(tmp_path, delta), bundles)
        assert full.full_calls == 1 and len(delta.incremental_deltas) == 1
        assert len(threads) == 2, "the full pass's cursor and the delta (its cursor reuses it)"
        assert full.loop_thread not in threads and delta.loop_thread not in threads

    def test_an_entity_full_pass_over_rows_is_built_off_the_loop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import podcast_scraper.enrichment.executor as executor_module

        bundles = [_make_episode(tmp_path, "0001 - ep")]
        enricher = _LoopThreadRecorder()
        enricher._manifest = EnricherManifest(
            id="corpus_inc",
            version="1.0.0",
            scope=EnricherScope.ENTITY,
            tier=EnricherTier.DETERMINISTIC,
            reads=[".gi.json"],
            writes="corpus_inc.json",
            description="records full vs incremental dispatch",
            supports_incremental=True,
        )
        built: list[int] = []

        def full_pass(_self, enricher_id, all_bundles):
            built.append(threading.get_ident())
            from podcast_scraper.corpus_delta import build_delta

            return build_delta({}, {}, all_bundles), None

        monkeypatch.setattr(executor_module, "corpus_served_from_rows", lambda: True)
        monkeypatch.setattr(EnrichmentExecutor, "_rows_entity_full_pass", full_pass)
        monkeypatch.setattr(EnrichmentExecutor, "_publish_rows", lambda *_a, **_k: _noop())
        monkeypatch.setattr(EnrichmentExecutor, "_incremental_delta_for", lambda *_a: None)
        monkeypatch.setattr(EnrichmentExecutor, "_write_incremental_cursor", lambda *_a: None)
        _run(_corpus_executor(tmp_path, enricher), bundles)
        assert len(built) == 1 and len(enricher.incremental_deltas) == 1
        assert built[0] != enricher.loop_thread


async def _noop() -> None:
    return None


class _TwoStepEnricher(_CountingEnricher):
    """An episode enricher whose run awaits twice, as a sync body behind ``to_thread`` and its
    write do: each step needs the loop back before the next."""

    def __init__(self, enricher_id: str) -> None:
        super().__init__()
        self._manifest = EnricherManifest(
            id=enricher_id,
            version="1.0.0",
            scope=EnricherScope.EPISODE,
            tier=EnricherTier.DETERMINISTIC,
            reads=[],
            writes=f"{enricher_id}.json",
            description="awaits two short steps",
        )

    async def enrich(self, *, bundle, corpus_root, all_bundles, config, ctx) -> EnricherResult:
        await asyncio.to_thread(time.sleep, 0.01)
        await asyncio.to_thread(time.sleep, 0.01)
        return await super().enrich(
            bundle=bundle, corpus_root=corpus_root, all_bundles=all_bundles, config=config, ctx=ctx
        )


class TestNoStalenessScanOnTheLoop:
    """rh6 run 9ce83fef (2026-12-07, over rows): each episode enricher's staleness decision reads
    the item's previous output, the build's inputs map and the item's GI and KG from the database,
    about 32 ms an item on the rehearsal database, and the run took it on the loop thread for all
    3,611 bundles. insight_density's one stale item timed out at its 5 s cap after 40.8 s, held
    behind insight_sentiment's scan; insight_sentiment's then after 88.9 s behind
    insight_density's. A decision runs on a worker thread, so a co-running enricher's run returns
    within its cap."""

    def test_a_slow_scan_does_not_time_out_a_co_running_enrichers_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from podcast_scraper.enrichment.staleness import StalenessDecision

        bundles = [_make_episode(tmp_path, f"{i:04d} - ep") for i in range(40)]
        quick, scanner = _TwoStepEnricher("quick"), _TwoStepEnricher("scanner")

        def staleness_for(self, enricher, bundle, opts, scan=None):
            if enricher.manifest.id == "quick":
                return StalenessDecision(bundle is bundles[0], "first only")
            time.sleep(0.05)  # 40 items: 2 s, against quick's 1 s cap
            return StalenessDecision(False, "inputs_unchanged")

        monkeypatch.setattr(EnrichmentExecutor, "_staleness_for", staleness_for)
        registry = EnricherRegistry()
        registry.register(quick)
        registry.register(scanner)
        executor = EnrichmentExecutor(
            corpus_root=tmp_path,
            registry=registry,
            enricher_set=EnricherSet(
                enabled_enrichers=["quick", "scanner"],
                per_enricher_config={"quick": {"expected_duration_s": 1}},
            ),
        )
        summary = _run(executor, bundles)
        assert quick.calls == [bundles[0].stem], summary

    def test_a_run_over_rows_reads_each_fingerprint_and_each_published_build_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Per item, the map read 10 ms and the GI/KG fingerprint 21 ms, and each episode enricher
        took both again for every item."""
        from podcast_scraper.enrichment import rows_inputs
        from podcast_scraper.enrichment.staleness import item_input_fingerprint_of

        bundles = [
            dataclasses.replace(_make_episode(tmp_path, f"{i:04d} - ep"), item_id=i)
            for i in range(1, 4)
        ]
        recorded = {
            "input_fingerprint": item_input_fingerprint_of({}, {}),
            "enricher_version": "1.0.0",
            "schema_version": "1.0",
        }
        fingerprinted: list[int] = []
        read: list[str] = []

        def gi_doc(item_id, conn=None):
            fingerprinted.append(item_id)
            return {}

        def published(enricher_id):
            read.append(enricher_id)
            return rows_inputs.Published(
                7,
                "1.0.0",
                {"build_id": 7, "fingerprints": {f"n{b.item_id}": recorded for b in bundles}},
                {b.item_id: f"n{b.item_id}" for b in bundles},
            )

        monkeypatch.setattr(rows_inputs, "gi_doc", gi_doc)
        monkeypatch.setattr(rows_inputs, "kg_doc", lambda item_id, conn=None: {})
        monkeypatch.setattr(rows_inputs, "full_docs", _full_docs_of_the_stubs)
        monkeypatch.setattr(rows_inputs, "published", published)
        first, second = _TwoStepEnricher("first"), _TwoStepEnricher("second")
        registry = EnricherRegistry()
        registry.register(first)
        registry.register(second)
        executor = EnrichmentExecutor(
            corpus_root=tmp_path,
            registry=registry,
            enricher_set=EnricherSet(enabled_enrichers=["first", "second"]),
        )
        _run(executor, bundles)
        assert first.calls == second.calls == [], "every item is current"
        assert sorted(fingerprinted) == [1, 2, 3]
        assert sorted(read) == ["first", "second"]

    def test_a_cancelled_run_stops_its_scan_thread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cancelled task (Ctrl-C) never sets the run's cancel event, so the scan thread went on
        to the last item, about 76 s over rows, before ``asyncio.run`` could return."""
        from podcast_scraper.enrichment.staleness import StalenessDecision

        bundles = [_make_episode(tmp_path, f"{i:04d} - ep") for i in range(40)]
        decided: list[str] = []

        def staleness_for(self, enricher, bundle, opts, scan=None):
            time.sleep(0.05)
            decided.append(bundle.stem)
            return StalenessDecision(False, "inputs_unchanged")

        monkeypatch.setattr(EnrichmentExecutor, "_staleness_for", staleness_for)
        executor = _executor(tmp_path, _TwoStepEnricher("counter"))

        async def cancel_part_way() -> None:
            task = asyncio.ensure_future(
                executor.run(episode_bundles=bundles, options=ExecutorOptions())
            )
            await asyncio.sleep(0.3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(cancel_part_way())
        assert len(decided) < 15, f"the scan went on to item {len(decided)} of 40"


class _NamedCorpusIncrementalEnricher(_CorpusIncrementalEnricher):
    def __init__(self, enricher_id: str) -> None:
        super().__init__()
        self._manifest = dataclasses.replace(
            self._manifest, id=enricher_id, writes=f"{enricher_id}.json"
        )


class TestOneDocumentBuildPerItemARun:
    """Over rows an item's fingerprints rebuild its GI and KG: the staleness scan's input
    fingerprint, the stamp on a re-run item's output, and every incremental enricher's delta or
    cursor took them again. On rh6 (job 10, 2026-12-07) person_web's and org_web's delta walks, two
    full rebuilds about 409 s each, ran beside the corpus four, three of which hit their 300 s cap.
    A run builds each item's documents once and takes both fingerprints from them."""

    def _counted_docs(self, monkeypatch: pytest.MonkeyPatch, bundles) -> dict[str, list[int]]:
        from podcast_scraper.enrichment import rows_inputs

        built: dict[str, list[int]] = {"gi": [], "kg": []}

        def gi_doc(item_id, conn=None):
            built["gi"].append(item_id)
            return {"nodes": [{"type": "Insight", "id": f"i{item_id}"}]}

        def kg_doc(item_id, conn=None):
            built["kg"].append(item_id)
            return {"nodes": [{"type": "Topic", "id": f"t{item_id}"}]}

        monkeypatch.setattr(rows_inputs, "gi_doc", gi_doc)
        monkeypatch.setattr(rows_inputs, "kg_doc", kg_doc)
        monkeypatch.setattr(rows_inputs, "full_docs", _full_docs_of_the_stubs)
        monkeypatch.setattr(
            rows_inputs, "published", lambda enricher_id: rows_inputs.Published(None)
        )
        return built

    def test_the_scan_builds_the_documents_in_batches_and_not_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Batch 3 item 11: the scan builds ``rows_inputs.WINDOW`` items' documents a statement
        (the same documents, 0 of 3,842 differing on the rehearsal copy), then reads each item's
        fingerprints from them."""
        from podcast_scraper.enrichment import rows_inputs
        from podcast_scraper.enrichment.executor import _StalenessScan

        bundles = [
            dataclasses.replace(_make_episode(tmp_path, f"{i:04d} - ep"), item_id=i)
            for i in range(1, 121)
        ]
        built = self._counted_docs(monkeypatch, bundles)
        batches: list[int] = []

        def full_docs(item_ids):
            batches.append(len(item_ids))
            return _full_docs_of_the_stubs(item_ids)

        monkeypatch.setattr(rows_inputs, "full_docs", full_docs)
        scan = _StalenessScan()
        scan.prefetch(bundles)
        fingerprints = [scan.fingerprint(b) for b in bundles]
        assert batches == [50, 50, 20]
        assert sorted(built["gi"]) == sorted(built["kg"]) == list(range(1, 121))
        assert fingerprints == [_StalenessScan().fingerprint(b) for b in bundles]

    def test_a_run_builds_each_items_documents_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bundles = [
            dataclasses.replace(_make_episode(tmp_path, f"{i:04d} - ep"), item_id=i)
            for i in range(1, 4)
        ]
        built = self._counted_docs(monkeypatch, bundles)
        episode = _CountingEnricher()
        first, second = (_NamedCorpusIncrementalEnricher(n) for n in ("inc_a", "inc_b"))
        registry = EnricherRegistry()
        for enricher in (episode, first, second):
            registry.register(enricher)
        executor = EnrichmentExecutor(
            corpus_root=tmp_path,
            registry=registry,
            enricher_set=EnricherSet(enabled_enrichers=["counter", "inc_a", "inc_b"]),
        )
        _run(executor, bundles)
        assert len(episode.calls) == 3 and first.full_calls == second.full_calls == 1
        _run(executor, bundles)
        assert len(first.incremental_deltas) == len(second.incremental_deltas) == 1
        assert sorted(built["gi"]) == sorted(built["kg"]) == [1, 1, 2, 2, 3, 3], f"{built}"

    def test_a_dry_run_builds_each_items_documents_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bundles = [
            dataclasses.replace(_make_episode(tmp_path, f"{i:04d} - ep"), item_id=i)
            for i in range(1, 4)
        ]
        built = self._counted_docs(monkeypatch, bundles)
        episode = _CountingEnricher()
        first, second = (_NamedCorpusIncrementalEnricher(n) for n in ("inc_a", "inc_b"))
        registry = EnricherRegistry()
        for enricher in (episode, first, second):
            registry.register(enricher)
        executor = EnrichmentExecutor(
            corpus_root=tmp_path,
            registry=registry,
            enricher_set=EnricherSet(enabled_enrichers=["counter", "inc_a", "inc_b"]),
        )
        _run(executor, bundles)
        built["gi"].clear()
        built["kg"].clear()
        executor.staleness(episode_bundles=bundles)
        assert sorted(built["gi"]) == sorted(built["kg"]) == [1, 2, 3], f"{built}"

    def test_the_shared_fingerprints_are_the_stored_definitions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No delta cursor or inputs map is invalidated: over the app-validation corpus's 55 GI
        and KG documents, the run's shared fingerprints digest to what main (df6d1b23e)'s
        ``item_input_fingerprint`` and ``episode_derivation_fingerprint`` gave for them."""
        import hashlib

        from podcast_scraper.enrichment import rows_inputs
        from podcast_scraper.enrichment.executor import _StalenessScan

        root = Path(__file__).parents[2] / "fixtures" / "app-validation-corpus" / "v3"
        docs = {}
        for i, gi_path in enumerate(sorted(root.rglob("*.gi.json")), start=1):
            kg_path = gi_path.with_name(gi_path.name[: -len(".gi.json")] + ".kg.json")
            kg = json.loads(kg_path.read_text(encoding="utf-8")) if kg_path.is_file() else {}
            gi = json.loads(gi_path.read_text(encoding="utf-8"))
            docs[i] = (gi_path.relative_to(root).as_posix(), gi, kg)
        monkeypatch.setattr(rows_inputs, "gi_doc", lambda item_id, conn=None: docs[item_id][1])
        monkeypatch.setattr(rows_inputs, "kg_doc", lambda item_id, conn=None: docs[item_id][2])
        scan = _StalenessScan()
        inputs, derivations = {}, {}
        for i, (name, _gi, _kg) in docs.items():
            bundle = EpisodeArtifactBundle(
                metadata_path=Path(name),
                gi_path=None,
                kg_path=None,
                bridge_path=None,
                episode_id=name,
                stem=name,
                item_id=i,
            )
            inputs[name] = scan.fingerprint(bundle)
            derivations[name] = scan.derivation(bundle)

        def digest(values: dict) -> str:
            return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

        assert len(docs) == 55
        assert digest(inputs) == "135f3f19638e5e2c79b21e1000e5dec72394e92e50fd173e3381617d27133398"
        assert (
            digest(derivations)
            == "5456343f964faf1f208e8ee224d3cb5cb3782362b280203a101828e054533587"
        )

    def test_a_re_run_item_is_stamped_with_the_fingerprint_its_decision_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The stamp is ``item_input_fingerprint`` of the documents the staleness decision read,
        taken from the run's scan. The GI here changes after the first build, as a concurrent
        rewrite would: a stamp read afresh would record the new input as consumed although the
        run derived from the old one, and the next run would skip the item."""
        from podcast_scraper.enrichment import rows_inputs
        from podcast_scraper.enrichment.staleness import item_input_fingerprint_of

        bundle = dataclasses.replace(_make_episode(tmp_path, "0001 - ep"), item_id=1)
        builds: list[int] = []

        def gi_doc(item_id, conn=None):
            builds.append(item_id)
            return {"nodes": [{"type": "Insight", "id": f"v{len(builds)}"}]}

        monkeypatch.setattr(rows_inputs, "gi_doc", gi_doc)
        monkeypatch.setattr(rows_inputs, "kg_doc", lambda item_id, conn=None: {})
        monkeypatch.setattr(rows_inputs, "full_docs", _full_docs_of_the_stubs)
        monkeypatch.setattr(
            rows_inputs, "published", lambda enricher_id: rows_inputs.Published(None)
        )
        enricher = _CountingEnricher()
        _run(_executor(tmp_path, enricher), [bundle])
        assert enricher.calls == [bundle.stem], "no previous output: the item re-runs"

        stamped = json.loads(
            episode_enrichment_path(bundle, "counter.json").read_text(encoding="utf-8")
        )["input_fingerprint"]
        decided = item_input_fingerprint_of({"nodes": [{"type": "Insight", "id": "v1"}]}, {})
        assert stamped == decided
        assert stamped != item_input_fingerprint_of(gi_doc(1), {})
