"""The nightly over rows (plan row 24, item 7e): on the app fixture, a run served from rows over a
corpus dir holding only the operator's files writes the envelopes the run over the files writes.

The enrichers are public's registered deterministic set (``topic_cooccurrence_corpus``; Common's
eleven are not installed in this repo) and an episode-scope probe reading what public's loaders
give from rows (the KG's topics and publish date, the bridge, the metadata's duration), so both
scopes and every rows loader but GI run through the executor. GI is not read: public's import
writes no insight rows (``test_loaders_over_rows`` says why). Compared per envelope: the path under
the corpus dir and ``data``. Not compared: ``input_fingerprint`` (files hash the files, rows the
canonical JSON of the rows' documents, so the two never agree by design) and the run's own fields.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, Dict

import pytest

from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, ENV_SERVED_FROM_ROWS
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
from tests.integration.conftest import APP_VALIDATION_CORPUS
from tests.integration.enrichment.test_loaders_over_rows import _instant

pytestmark = [pytest.mark.integration, pytest.mark.app]

#: The operator's files: what a corpus dir served from rows still holds.
OPERATOR_FILES = {"viewer_operator.yaml": "profile: cloud_balanced\n"}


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
                "topics": sorted(str(n.get("id")) for n in kept),
                "published": _instant(L.publish_date(kg)),
                "bridge": L.load_bridge(bundle),
                "duration": L.episode_duration_seconds(L.load_metadata(bundle)),
            },
        )


def _run(root: Path, *, force: bool) -> Dict[str, Any]:
    registry = EnricherRegistry()
    register_deterministic_enrichers(registry)
    probe = _ProbeEnricher()
    registry.register(probe)
    ids = registry.all_ids()
    executor = EnrichmentExecutor(
        corpus_root=root, registry=registry, enricher_set=EnricherSet(enabled_enrichers=ids)
    )
    bundles = discover_episode_bundles(root)
    result = asyncio.run(
        executor.run(episode_bundles=bundles, options=ExecutorOptions(force=force))
    )
    assert result.status == "ok", result.run_summary
    out: Dict[str, Any] = {}
    for e in map(registry.get, ids):
        writes = e.manifest.writes
        if e.manifest.scope is EnricherScope.EPISODE:
            found = sorted(root.glob(f"feeds/**/enrichments/*.{writes}"))
        else:
            found = [root / "enrichments" / writes]
        for path in found:
            env = json.loads(path.read_text(encoding="utf-8"))
            out[path.relative_to(root).as_posix()] = env["data"]
    return out


def test_the_nightly_over_rows_writes_the_envelopes_the_files_run_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    # Envelopes only: no publish in either run (the publish over rows has its own tests).
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = tmp_path / "files"
    shutil.copytree(APP_VALIDATION_CORPUS, files)
    episodes = len(discover_episode_bundles(files))
    want = _run(files, force=True)
    catalog_cache.cached_catalog(files)

    served = tmp_path / "served"
    served.mkdir()
    for name, body in OPERATOR_FILES.items():
        (served / name).write_text(body, encoding="utf-8")
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        got = _run(served, force=False)

    assert sorted(got) == sorted(want)
    differ = sorted(k for k in want if want[k] != got[k])
    assert differ == []
    # Not vacuous: both scopes wrote, and the probe read topics and a duration.
    probes = [v for k, v in want.items() if k.endswith(".rows_probe.json")]
    assert len(probes) == episodes > 0
    assert any(p["topics"] for p in probes) and any(p["duration"] for p in probes)
    assert "enrichments/topic_cooccurrence_corpus.json" in want
