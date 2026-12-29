"""The nightly over rows (plan row 24, item 7e): on the app fixture, a run over a corpus dir
holding only the operator's files publishes its outputs onto the rows, and leaves the dir as it
was.

The enrichers are public's registered deterministic set (``topic_cooccurrence_corpus``; Common's
eleven are not installed in this repo) and an episode-scope probe reading what public's loaders
give from rows (the KG's topics and publish date, the bridge, the metadata's duration), so both
scopes and every rows loader but GI run through the executor. GI is not read: public's import
writes no insight rows (``test_loaders_over_rows`` says why).
"""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict

import pytest
from sqlalchemy import select, update

from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.enrichers import _loaders as L, register_deterministic_enrichers
from podcast_scraper.enrichment.executor import EnrichmentExecutor, ExecutorOptions
from podcast_scraper.enrichment.paths import discover_episode_bundles
from podcast_scraper.enrichment.protocol import (
    EnricherManifest,
    EnricherResult,
    EnricherScope,
    EnricherSet,
    EnricherTier,
    EpisodeArtifactBundle,
)
from podcast_scraper.enrichment.registry import EnricherRegistry
from podcast_scraper.server import catalog_cache
from tests._enrichment_run import assert_run_ok
from tests.integration.conftest import APP_VALIDATION_CORPUS
from tests.integration.enrichment.test_loaders_over_rows import _instant

pytestmark = [pytest.mark.integration, pytest.mark.app]

#: The operator's files: what a corpus dir served from rows still holds.
OPERATOR_FILES = {"viewer_operator.yaml": "profile: cloud_balanced\n"}
#: What the run writes about itself there (its event log, summary, health and status, which the
#: enrichment routes read): no envelope and no pending file. With Common's enrichers installed,
#: also news_connection's history, an operator-plane run log that stays a file (Common
#: docs/wip/enrichers_off_corpus_dir.md, row 24 item 10): no surface reads it back.
RUN_STATE = [
    ".viewer/enrichment_health.json",
    ".viewer/enrichment_status.json",
    "enrichments/run.jsonl",
    "enrichments/run_summary.json",
]
NEWS_CONNECTION_HISTORY = "enrichments/news_connection_history.jsonl"
#: The clock both runs are given (each enricher's config ``now``).
_NOW = "2026-12-01T00:00:00+00:00"


def _run_state(enricher_ids: list[str]) -> list[str]:
    """The run-state files a run of *enricher_ids* leaves in the corpus dir."""
    return [*RUN_STATE, *([NEWS_CONNECTION_HISTORY] if "news_connection" in enricher_ids else [])]


class _ProbeEnricher:
    """Episode scope: writes what it read through the loaders."""

    manifest = EnricherManifest(
        id="rows_probe",
        version="1.0.0",
        scope=EnricherScope.EPISODE,
        tier=EnricherTier.DETERMINISTIC,
        reads=["kg", "bridge", "metadata"],
        writes="rows_probe.json",
        description="test",
    )

    async def enrich(self, *, bundle: EpisodeArtifactBundle | None, **_kw: Any) -> EnricherResult:
        assert bundle is not None
        kg = L.load_kg(bundle)
        kept, _dropped = L.partition_topic_nodes(kg)
        return EnricherResult(
            status="ok",
            data={
                "episode_id": bundle.episode_id,
                "topics": sorted(str(n.get("id")) for n in kept),
                "published": _instant(L.publish_date(kg)),
                "bridge": L.load_bridge(bundle),
                "duration": L.episode_duration_seconds(L.load_metadata(bundle)),
            },
        )


def _run(root: Path, *, force: bool) -> tuple[Dict[str, Any], list[str]]:
    """Run the registered set and the probe over ``root``; the envelope files the run left under
    it (``data`` by path) and the enricher ids."""
    registry = EnricherRegistry()
    register_deterministic_enrichers(registry)
    registry.register(_ProbeEnricher())
    ids = registry.all_ids()
    # One clock for both runs: an enricher whose output depends on the time (a decay, a window,
    # the instant it records) publishes the same output only at the same ``now`` (item 29).
    clock = {eid: {"now": _NOW} for eid in ids}
    executor = EnrichmentExecutor(
        corpus_root=root,
        registry=registry,
        enricher_set=EnricherSet(enabled_enrichers=ids, per_enricher_config=clock),
    )
    bundles = discover_episode_bundles(root, viewer=Viewer.ADMIN)
    result = asyncio.run(
        executor.run(episode_bundles=bundles, options=ExecutorOptions(force=force))
    )
    assert_run_ok(result)
    out: Dict[str, Any] = {}
    for e in map(registry.get, ids):
        writes = e.manifest.writes
        if e.manifest.scope is EnricherScope.EPISODE:
            found = sorted(root.glob(f"feeds/**/enrichments/*.{writes}"))
        else:
            found = [p for p in [root / "enrichments" / writes] if p.is_file()]
        for path in found:
            env = json.loads(path.read_text(encoding="utf-8"))
            out[path.relative_to(root).as_posix()] = env["data"]
    return out, list(ids)


def _built(enricher_ids: list[str]) -> Dict[str, Any]:
    """The published builds of ``enricher_ids`` as ``{enricher_id: data}`` for a corpus output
    and ``{enricher_id/episode_id: data}`` for an episode's."""
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.enrichment_envelopes import corpus_envelope
    from podcast_scraper.db.intents import item_enrichments
    from podcast_scraper.db.schema import content_items

    out: Dict[str, Any] = {}
    with read_connection(corpus_ro_engine()) as conn:
        items = [r[0] for r in conn.execute(select(content_items.c.item_id)).all()]
        for row in item_enrichments(conn, items, enricher_ids):
            out[f"{row['enricher_id']}/{row['output']['episode_id']}"] = row["output"]
        for eid in enricher_ids:
            env = corpus_envelope(conn, eid)
            if env is not None and env["data"]:
                out[eid] = env["data"]
    return out


def _served(tmp_path: Path) -> Path:
    served = tmp_path / "served"
    served.mkdir()
    for name, body in OPERATOR_FILES.items():
        (served / name).write_text(body, encoding="utf-8")
    return served


def _over_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests._database import worker_database_url

    monkeypatch.setenv(ENV_PIPELINE_RW_URL, str(worker_database_url()))


def _files(served: Path) -> list[str]:
    return sorted(p.relative_to(served).as_posix() for p in served.rglob("*") if p.is_file())


def _expected_from_the_fixture() -> tuple[Dict[str, Any], Dict[str, Any]]:
    """What the run must publish, computed from the fixture's own files and not through the
    loaders or the enricher: the probe's data per episode (``episode_id`` the file's, topics the
    KG's Topic ids minus the conversational filler, the publish instant, the bridge document,
    the metadata's duration), and ``topic_cooccurrence_corpus``'s data (a pair of topics sharing
    episodes, scored by lift, PMI and NPMI once both recur and neither only ever appears with
    the other)."""
    import math
    from itertools import combinations

    from podcast_scraper.kg.filters import is_filler_topic

    probes: Dict[str, Any] = {}
    topic_ids: list[list[str]] = []
    labels: Dict[tuple[str, str], tuple[str, str]] = {}
    filtered = 0
    for meta_path in sorted(APP_VALIDATION_CORPUS.glob("feeds/**/*.metadata.json")):
        read = lambda suffix: json.loads(  # noqa: E731
            meta_path.with_name(meta_path.name.replace(".metadata.json", suffix)).read_text("utf-8")
        )
        meta, kg, bridge = read(".metadata.json"), read(".kg.json"), read(".bridge.json")
        nodes = kg["nodes"]
        kept = []
        for n in nodes:
            if n["type"] != "Topic":
                continue
            props = n.get("properties") or {}
            if is_filler_topic(props.get("label") or n["id"], props.get("slug") or None):
                filtered += 1
                continue
            kept.append(n)
        published = next(
            n["properties"]["published_at"] for n in nodes if n["type"] == "ContentItem"
        )
        episode = meta["episode"]
        probes[episode["episode_id"]] = {
            "episode_id": episode["episode_id"],
            "topics": sorted(n["id"] for n in kept),
            "published": _instant(published),
            "bridge": bridge,
            "duration": float(episode["duration_seconds"]),
        }
        ids = sorted({n["id"] for n in kept})
        topic_ids.append(ids)
        named = {n["id"]: n["properties"]["label"] for n in kept}
        # A topic's label varies by episode; a pair carries the labels of the last episode (in
        # path order) that holds both.
        labels.update({(a, b): (named[a], named[b]) for a, b in combinations(ids, 2)})

    n = len(topic_ids)
    df: Dict[str, int] = {}
    together: Dict[tuple[str, str], int] = {}
    for ids in topic_ids:
        for t in ids:
            df[t] = df.get(t, 0) + 1
        for pair in combinations(ids, 2):
            together[pair] = together.get(pair, 0) + 1
    pairs: list[Dict[str, Any]] = []
    below_floor = saturated = 0
    for (a, b), cnt in sorted(together.items(), key=lambda kv: (-kv[1], kv[0])):
        if df[a] < 2 or df[b] < 2:
            below_floor += 1
        elif max(df[a], df[b]) <= cnt:
            saturated += 1
        else:
            lift = cnt * n / (df[a] * df[b])
            pmi = math.log2(lift)
            pairs.append(
                {
                    "topic_a_id": a,
                    "topic_b_id": b,
                    "topic_a_label": labels[a, b][0],
                    "topic_b_label": labels[a, b][1],
                    "episode_count": cnt,
                    "topic_a_episode_count": df[a],
                    "topic_b_episode_count": df[b],
                    "lift": round(lift, 4),
                    "pmi": round(pmi, 4),
                    "npmi": round(pmi / -math.log2(cnt / n), 4) if cnt < n and pmi else 0.0,
                }
            )
    cooccurrence = {
        "episode_count": n,
        "pairs": pairs,
        "min_topic_episode_count": 2,
        "pairs_below_min_topic_df": below_floor,
        "topics_filtered_as_filler": filtered,
        "pairs_without_independent_recurrence": saturated,
        "partial_reason": None,
    }
    return probes, cooccurrence


def test_the_nightly_over_rows_publishes_both_scopes_and_leaves_the_dir_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    served = _served(tmp_path)
    _over_rows(monkeypatch)
    episodes = len(discover_episode_bundles(served, viewer=Viewer.ADMIN))
    with corpus_rows_settled():
        by_path, ids = _run(served, force=False)
        got = _built(ids)

    assert by_path == {}
    assert _files(served) == sorted([*OPERATOR_FILES, *_run_state(ids)])

    want_probes, want_cooccurrence = _expected_from_the_fixture()
    assert len(want_probes) == episodes > 0
    # Not vacuous: the fixture holds topics, durations and pairs to publish.
    assert any(p["topics"] for p in want_probes.values())
    assert any(p["duration"] for p in want_probes.values())
    assert want_cooccurrence["pairs"]
    assert {k[len("rows_probe/") :] for k in got if k.startswith("rows_probe/")} == set(want_probes)
    for episode_id, want in want_probes.items():
        assert got[f"rows_probe/{episode_id}"] == want, episode_id
    assert got["topic_cooccurrence_corpus"] == want_cooccurrence


class _Counted:
    """Episode scope, with the id and version of a build the import published: counts the
    episodes it runs for."""

    def __init__(self, manifest: EnricherManifest) -> None:
        self.manifest = manifest
        self.ran: list[str] = []

    async def enrich(self, *, bundle: EpisodeArtifactBundle | None, **_kw: Any) -> EnricherResult:
        assert bundle is not None
        self.ran.append(bundle.episode_id)
        return EnricherResult(status="ok", data={"episode_id": bundle.episode_id, "rerun": True})


def test_after_the_seed_the_first_nightly_over_rows_re_runs_only_a_changed_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Database's cut-over order: import the files, ``db seed-enrichment-inputs``, then the
    nightly over rows. It finds every imported episode current; a changed input re-runs exactly
    that episode, and the new build holds it and every skipped one, from rows: the corpus dir
    holds only the operator's files before and after."""
    from podcast_scraper.db import rw_engine
    from podcast_scraper.db.enrichment_rows import seed_enrichment_inputs
    from podcast_scraper.db.schema import content_items, enrichment_builds
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    served = _served(tmp_path)
    _over_rows(monkeypatch)
    b, c = enrichment_builds.c, content_items.c
    with corpus_rows_settled():
        with rw_engine().begin() as conn:
            version = conn.execute(
                select(b.enricher_version).where(
                    b.enricher_id == "insight_density", b.state == "published"
                )
            ).scalar_one()
            seeded = seed_enrichment_inputs(conn)
        before = {k: v for k, v in _built(["insight_density"]).items()}
        assert seeded.written["insight_density"] == len(before) > 1

        manifest = EnricherManifest(
            id="insight_density",
            version=version,
            scope=EnricherScope.EPISODE,
            tier=EnricherTier.DETERMINISTIC,
            reads=["gi", "kg"],
            writes="insight_density.json",
            description="test",
        )
        first = _Counted(manifest)
        _run_one(served, first)
        assert first.ran == []

        changed = sorted(k.split("/", 1)[1] for k in before)[0]
        with rw_engine().begin() as conn:
            conn.execute(
                update(content_items)
                .where(c.external_item_id == changed)
                .values(published_at=c.published_at + timedelta(days=1))
            )
        second = _Counted(manifest)
        _run_one(served, second)
        assert second.ran == [changed]
        after = _built(["insight_density"])

    assert _files(served) == sorted([*OPERATOR_FILES, *RUN_STATE])
    assert sorted(after) == sorted(before)
    assert after[f"insight_density/{changed}"] == {"episode_id": changed, "rerun": True}
    assert {k: v for k, v in after.items() if not k.endswith(changed)} == {
        k: v for k, v in before.items() if not k.endswith(changed)
    }


def _run_one(root: Path, enricher: Any, *, ok: bool = True, **options: Any) -> None:
    registry = EnricherRegistry()
    registry.register(enricher)
    executor = EnrichmentExecutor(
        corpus_root=root,
        registry=registry,
        enricher_set=EnricherSet(enabled_enrichers=[enricher.manifest.id]),
    )
    result = asyncio.run(
        executor.run(
            episode_bundles=discover_episode_bundles(root, viewer=Viewer.ADMIN),
            options=ExecutorOptions(**options),
        )
    )
    if ok:
        assert_run_ok(result)
    else:
        assert result.status == "failed"


def _a_counter(version: str = "1.0.0") -> _Counted:
    return _Counted(
        EnricherManifest(
            id="counter",
            version=version,
            scope=EnricherScope.EPISODE,
            tier=EnricherTier.DETERMINISTIC,
            reads=["gi", "kg"],
            writes="counter.json",
            description="test",
        )
    )


def _change_publish_date(episode_id: str) -> None:
    from podcast_scraper.db import rw_engine
    from podcast_scraper.db.schema import content_items

    c = content_items.c
    with rw_engine().begin() as conn:
        conn.execute(
            update(content_items)
            .where(c.external_item_id == episode_id)
            .values(published_at=c.published_at + timedelta(days=1))
        )


def test_a_second_nightly_over_rows_does_no_work_and_a_changed_episode_alone_re_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1649 over rows: the first run has no published build and runs every episode; the second
    finds each one current; an upstream change re-runs that episode alone, though the enricher's
    version is unchanged (a repair must not be silently skipped); ``force`` re-runs them all."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    served = _served(tmp_path)
    _over_rows(monkeypatch)
    episodes = sorted(b.episode_id for b in discover_episode_bundles(served, viewer=Viewer.ADMIN))
    assert len(episodes) > 1
    with corpus_rows_settled():
        first = _a_counter()
        _run_one(served, first)
        assert sorted(first.ran) == episodes

        second = _a_counter()
        _run_one(served, second)
        assert second.ran == [], "unchanged episodes were re-enriched"

        _change_publish_date(episodes[1])
        third = _a_counter()
        _run_one(served, third)
        assert third.ran == [episodes[1]]

        forced = _a_counter()
        _run_one(served, forced, force=True)
        assert sorted(forced.ran) == episodes
        assert sorted(_built(["counter"])) == [f"counter/{e}" for e in episodes]
    assert _files(served) == sorted([*OPERATOR_FILES, *RUN_STATE])


class _CorpusIncremental:
    """Corpus scope with a delta: records which path (full or incremental) ran, and the delta."""

    def __init__(self, version: str = "1.0.0", enricher_id: str = "corpus_inc") -> None:
        self.full_calls = 0
        self.deltas: list[Any] = []
        self.fail = False
        self.manifest = EnricherManifest(
            id=enricher_id,
            version=version,
            scope=EnricherScope.CORPUS,
            tier=EnricherTier.DETERMINISTIC,
            reads=["gi", "kg"],
            writes=f"{enricher_id}.json",
            description="records full vs incremental dispatch",
            supports_incremental=True,
        )

    async def enrich(self, **_kw: Any) -> EnricherResult:
        self.full_calls += 1
        return EnricherResult(status="ok", data={"mode": "full"}, records_written=1)

    async def enrich_incremental(self, *, delta: Any, **_kw: Any) -> EnricherResult:
        self.deltas.append(delta)
        if self.fail:
            return EnricherResult(status="failed", error="boom")
        return EnricherResult(status="ok", data={"mode": "incremental"}, records_written=1)


def _cursor(enricher_id: str = "corpus_inc") -> Any:
    from podcast_scraper.enrichment import rows_inputs

    return rows_inputs.meta_value(f"enrichment_cursor:{enricher_id}")


def test_a_corpus_enrichers_delta_runs_off_its_cursor_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RFC-118 over rows: the first run is full and writes the cursor as a ``corpus_meta`` row;
    the second gets a delta scoped to the change; a version bump or ``force`` runs full again; a
    run that fails does not advance the cursor, so the next still sees the change; a dry run counts
    what the dispatch would redo and runs nothing."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    served = _served(tmp_path)
    _over_rows(monkeypatch)
    episodes = sorted(b.episode_id for b in discover_episode_bundles(served, viewer=Viewer.ADMIN))

    def stale(enricher: _CorpusIncremental) -> tuple[Any, dict[str, int], list[str]]:
        registry = EnricherRegistry()
        registry.register(enricher)
        executor = EnrichmentExecutor(
            corpus_root=served,
            registry=registry,
            enricher_set=EnricherSet(enabled_enrichers=["corpus_inc"]),
        )
        (count,) = executor.staleness(
            episode_bundles=discover_episode_bundles(served, viewer=Viewer.ADMIN)
        )
        return count.stale, count.reasons, count.stale_items

    with corpus_rows_settled():
        assert _cursor() is None
        assert stale(_CorpusIncremental()) == (len(episodes), {"full_pass": len(episodes)}, [])
        first = _CorpusIncremental()
        _run_one(served, first)
        assert first.full_calls == 1 and first.deltas == []
        written = _cursor()
        assert written is not None and sorted(written["fingerprints"]) == episodes
        assert stale(_CorpusIncremental()) == (0, {}, [])

        _change_publish_date(episodes[1])
        assert stale(_CorpusIncremental()) == (1, {"changed": 1}, [episodes[1]])
        failing = _CorpusIncremental()
        failing.fail = True
        _run_one(served, failing, ok=False)
        assert _cursor() == written, "the cursor advanced on a failed run"
        recovering = _CorpusIncremental()
        _run_one(served, recovering)
        assert recovering.full_calls == 0 and len(recovering.deltas) == 1
        assert recovering.deltas[0].changed_ids == {episodes[1]}
        assert _cursor() != written

        bumped = _CorpusIncremental(version="2.0.0")
        _run_one(served, bumped)
        assert bumped.full_calls == 1 and bumped.deltas == []
        forced = _CorpusIncremental(version="2.0.0")
        _run_one(served, forced, force=True)
        assert forced.full_calls == 1 and forced.deltas == []
    assert _files(served) == sorted([*OPERATOR_FILES, *RUN_STATE])


def test_an_enricher_whose_output_is_not_imported_still_runs_incrementally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``topic_similarity``'s output is not published (``NOT_IMPORTED``: no surface reads it), so
    its publish ends ``nothing_to_publish``. Its delta cursor is about the run's inputs, not
    about rows having been published, so the second run is a delta pass all the same."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    served = _served(tmp_path)
    _over_rows(monkeypatch)
    episodes = sorted(b.episode_id for b in discover_episode_bundles(served, viewer=Viewer.ADMIN))
    with corpus_rows_settled():
        first = _CorpusIncremental(enricher_id="topic_similarity")
        _run_one(served, first)
        assert first.full_calls == 1 and first.deltas == []
        written = _cursor("topic_similarity")
        assert written is not None and sorted(written["fingerprints"]) == episodes

        _change_publish_date(episodes[1])
        second = _CorpusIncremental(enricher_id="topic_similarity")
        _run_one(served, second)
        assert second.full_calls == 0 and len(second.deltas) == 1
        assert second.deltas[0].changed_ids == {episodes[1]}


class _EntityLike:
    """Entity scope with the contract of Common's person_web (not installed here): ``enrich``
    carries forward the rows of its file in the corpus dir, ``enrich_incremental`` those of the
    previous output it is given. It derives no new person, as a run whose budget is spent."""

    def __init__(self, version: str) -> None:
        self.manifest = EnricherManifest(
            id="person_web",
            version=version,
            scope=EnricherScope.ENTITY,
            tier=EnricherTier.DETERMINISTIC,
            reads=["kg"],
            writes="person_web.json",
            description="test",
            supports_incremental=True,
        )
        self.runs: list[str] = []

    async def enrich(self, *, corpus_root: Path, **_kw: Any) -> EnricherResult:
        self.runs.append("full")
        try:
            doc = json.loads((corpus_root / "enrichments" / "person_web.json").read_text("utf-8"))
            persons = list(doc["data"]["persons"])
        except (OSError, ValueError, KeyError):
            persons = []
        return EnricherResult(status="ok", data={"provider": "fixture", "persons": persons})

    async def enrich_incremental(
        self, *, prior_output: Dict[str, Any] | None, **_kw: Any
    ) -> EnricherResult:
        self.runs.append("delta")
        persons = list((prior_output or {}).get("persons") or [])
        return EnricherResult(status="ok", data={"provider": "fixture", "persons": persons})


def _published_persons() -> list[str]:
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.enrichment_envelopes import corpus_envelope

    with read_connection(corpus_ro_engine()) as conn:
        env = corpus_envelope(conn, "person_web")
    assert env is not None
    return sorted(p["person_id"] for p in env["data"]["persons"])


def _person_web_version() -> str:
    from podcast_scraper.db import rw_engine
    from podcast_scraper.db.schema import enrichment_builds

    b = enrichment_builds.c
    with rw_engine().connect() as conn:
        return str(
            conn.execute(
                select(b.enricher_version).where(
                    b.enricher_id == "person_web", b.state == "published"
                )
            ).scalar_one()
        )


def test_an_entity_enrichers_full_pass_over_rows_keeps_its_published_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No cursor, and the corpus dir holds no person_web.json (database, 2026-12-03): the full
    pass carries the published build's persons forward instead of publishing only what one run
    derives."""
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    served = _served(tmp_path)
    _over_rows(monkeypatch)
    with corpus_rows_settled():
        before = _published_persons()
        enricher = _EntityLike(_person_web_version())
        _run_one(served, enricher)
        after = _published_persons()

    assert enricher.runs == ["delta"]
    assert len(before) > 1
    assert after == before
    assert _files(served) == sorted([*OPERATOR_FILES, *RUN_STATE])


def test_after_the_seed_an_entity_enrichers_first_nightly_over_rows_is_a_delta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``db seed-enrichment-inputs`` writes person_web's delta cursor from the rows, so the dry
    run finds no episode stale (not ``full_pass``) and the run keeps the published persons."""
    from podcast_scraper.db import rw_engine
    from podcast_scraper.db.enrichment_rows import seed_enrichment_inputs
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    served = _served(tmp_path)
    _over_rows(monkeypatch)
    with corpus_rows_settled():
        with rw_engine().begin() as conn:
            seeded = seed_enrichment_inputs(conn)
        bundles = discover_episode_bundles(served, viewer=Viewer.ADMIN)
        assert seeded.cursors.get("person_web") == len(bundles) > 0
        before = _published_persons()
        enricher = _EntityLike(_person_web_version())
        registry = EnricherRegistry()
        registry.register(enricher)
        executor = EnrichmentExecutor(
            corpus_root=served,
            registry=registry,
            enricher_set=EnricherSet(enabled_enrichers=["person_web"]),
        )
        (count,) = executor.staleness(episode_bundles=bundles)
        _run_one(served, enricher)
        after = _published_persons()

    assert (count.stale, count.items, count.reasons) == (0, len(bundles), {})
    assert enricher.runs == ["delta"]
    assert after == before and len(before) > 1


class _Note:
    """Corpus scope, one small output: a phase of these has a publish per enricher."""

    def __init__(self, enricher_id: str) -> None:
        self.manifest = EnricherManifest(
            id=enricher_id,
            version="1.0.0",
            scope=EnricherScope.CORPUS,
            tier=EnricherTier.DETERMINISTIC,
            reads=["kg"],
            writes=f"{enricher_id}.json",
            description="test",
        )

    async def enrich(self, **_kw: Any) -> EnricherResult:
        return EnricherResult(status="ok", data={"note": self.manifest.id})


def test_a_phase_of_more_publishes_than_pipeline_connections_lands_with_no_wait_for_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """docs/wip/ENRICHMENT-PUBLISH-POOL.md: on the nightly's 1 + 1 ``pipeline_rw`` pool, with a
    10 ms wait so any wait for a connection fails, a phase of six enrichers publishes all six.
    The publishes queue in the executor, which sizes their semaphore to the whole pool, so the
    run checks out no ``pipeline_rw`` connection outside a publish while one runs, and a publish
    never holds two."""
    import threading

    from sqlalchemy import event

    from podcast_scraper.db import engines, enrichment_rows
    from podcast_scraper.db.settings import (
        ENV_PIPELINE_MAX_OVERFLOW,
        ENV_PIPELINE_POOL_SIZE,
        ENV_POOL_TIMEOUT_S,
    )
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    served = _served(tmp_path)
    _over_rows(monkeypatch)
    for name, value in (
        (ENV_PIPELINE_POOL_SIZE, "1"),
        (ENV_PIPELINE_MAX_OVERFLOW, "1"),
        (ENV_POOL_TIMEOUT_S, "0.01"),
    ):
        monkeypatch.setenv(name, value)
    if engines._pipeline is not None:
        engines._pipeline[1].dispose()
    monkeypatch.setattr(engines, "_pipeline", None)

    publishing = threading.local()
    lock = threading.Lock()
    running = [0]
    outside_while_running = [0]
    held: Dict[int, int] = {}
    most_by_one_thread = [0]
    publish = enrichment_rows.publish_after_run

    def counted_publish(*a: Any, **kw: Any) -> Any:
        publishing.inside = True
        with lock:
            running[0] += 1
        try:
            return publish(*a, **kw)
        finally:
            publishing.inside = False
            with lock:
                running[0] -= 1

    def checkout(*_a: Any) -> None:
        me = threading.get_ident()
        with lock:
            held[me] = held.get(me, 0) + 1
            most_by_one_thread[0] = max(most_by_one_thread[0], held[me])
            if running[0] and not getattr(publishing, "inside", False):
                outside_while_running[0] += 1

    def checkin(*_a: Any) -> None:
        me = threading.get_ident()
        with lock:
            holder = me if held.get(me) else next(t for t, n in held.items() if n)
            held[holder] -= 1

    monkeypatch.setattr(enrichment_rows, "publish_after_run", counted_publish)
    pool = engines.pipeline_rw_engine().pool
    event.listen(pool, "checkout", checkout)
    event.listen(pool, "checkin", checkin)

    ids = [f"note_{i}" for i in range(6)]
    registry = EnricherRegistry()
    for eid in ids:
        registry.register(_Note(eid))
    executor = EnrichmentExecutor(
        corpus_root=served, registry=registry, enricher_set=EnricherSet(enabled_enrichers=ids)
    )
    with corpus_rows_settled():
        result = asyncio.run(
            executor.run(
                episode_bundles=discover_episode_bundles(served, viewer=Viewer.ADMIN),
                options=ExecutorOptions(),
            )
        )
        got = _built(ids)

    assert_run_ok(result)
    assert sorted(got) == sorted(ids), dict(enrichment_rows.OUTCOMES)
    assert outside_while_running[0] == 0
    assert most_by_one_thread[0] == 1
