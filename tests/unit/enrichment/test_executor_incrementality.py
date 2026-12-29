"""End-to-end incrementality through the executor (#1649).

``test_staleness.py`` covers the decision function. This file covers the thing that actually
matters: that the executor *acts* on it, and — more importantly — that an upstream repair is
not silently skipped. The runs over a real corpus's rows (a second run does no work, a changed
episode alone re-runs, a delta cursor) are ``tests/integration/enrichment/test_nightly_over_rows.py``'s;
here the rows readers are stubbed, and a publish is held in memory.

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
from typing import Any

import pytest

from podcast_scraper.enrichment.executor import (
    EnrichmentExecutor,
    ExecutorOptions,
)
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


@pytest.fixture(autouse=True)
def _held_publish_and_meta(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A run's publish and its ``corpus_meta`` rows (the delta cursors) held in memory: what a
    publish takes is the returned ``{enricher_id: RunOutputs}``, and a published enricher's previous output is
    what its last publish was given."""
    from podcast_scraper.db import enrichment_rows
    from podcast_scraper.enrichment import rows_inputs

    meta: dict[str, Any] = {}
    published: dict[str, enrichment_rows.RunOutputs] = {}

    def publish(_root: Path, enricher_id: str, *, run: enrichment_rows.RunOutputs) -> str:
        published[enricher_id] = run
        return "published"

    def previous(enricher_id: str) -> Any:
        run = published.get(enricher_id)
        if run is None:
            return None
        return next(iter(run.envelopes.values()), None)

    monkeypatch.setattr(enrichment_rows, "publish_after_run", publish)
    monkeypatch.setattr(rows_inputs, "meta_value", meta.get)
    monkeypatch.setattr(rows_inputs, "put_meta", meta.__setitem__)
    monkeypatch.setattr(rows_inputs, "corpus_previous", previous)
    return published


def _run(executor: EnrichmentExecutor, bundles, **opts):
    return asyncio.run(executor.run(episode_bundles=bundles, options=ExecutorOptions(**opts)))


def _full_docs_of_the_stubs(item_ids):
    """``rows_inputs.full_docs`` through a test's stubbed ``gi_doc``/``kg_doc``, read at call."""
    from podcast_scraper.enrichment import rows_inputs

    return {i: (rows_inputs.gi_doc(i), rows_inputs.kg_doc(i)) for i in item_ids}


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
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        _held_publish_and_meta: dict[str, Any],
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

        [envelope] = _held_publish_and_meta["counter"].envelopes.values()
        stamped = envelope["input_fingerprint"]
        decided = item_input_fingerprint_of({"nodes": [{"type": "Insight", "id": "v1"}]}, {})
        assert stamped == decided
        assert stamped != item_input_fingerprint_of(gi_doc(1), {})
