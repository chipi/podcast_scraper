"""Served from rows with the corpus directory absent, /api/enrichment/stats judges each corpus
enricher from its published build, as it judges the files' envelopes (operator route 2, database
2026-11-30): no enricher with a build reads as never run.

Named, not hidden: the "artifacts newer" clock is the newest item's processing time under rows and
the newest GI/KG file's mtime from files (a checkout's time), so ``artifacts_newer`` is compared
only through the clock's own test (test_corpus_writer); ``topic_similarity`` is not imported
(``corpus_enrichments.NOT_IMPORTED``), so under rows it has no envelope and is no row of the
judgement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.app import create_app
from podcast_scraper.server.enrichment_staleness import REASON_ARTIFACTS_NEWER
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

ARTIFACTS_NEWER = REASON_ARTIFACTS_NEWER


def _stats(root: Path) -> Dict[str, Dict[str, Any]]:
    app = create_app(root, static_dir=False, enable_jobs_api=True)
    client = TestClient(app, raise_server_exceptions=False)
    got = client.get("/api/enrichment/stats", params={"path": str(root)})
    assert got.status_code == 200, got.text
    return {r["enricher_id"]: r for r in got.json()["enrichers"] if r["scope"] == "corpus"}


def _files_stats(root: Path) -> Dict[str, Dict[str, Any]]:
    """The oracle: each corpus enricher judged from the fixture's own envelope file (read straight
    from the json), as the staleness rule reads an envelope: its status, version and instant."""
    import json

    from podcast_scraper.enrichment.eval.admission import known_enricher_manifests
    from podcast_scraper.server.enrichment_staleness import (
        REASON_LAST_RUN_FAILED,
        REASON_NEVER_RAN,
        REASON_VERSION_CHANGED,
    )

    out: Dict[str, Dict[str, Any]] = {}
    for enricher_id, manifest in known_enricher_manifests().items():
        if manifest.scope.value != "corpus":
            continue
        path = root / "enrichments" / manifest.writes
        if not path.is_file():
            out[enricher_id] = {
                "last_status": None,
                "output_version": None,
                "reasons": [REASON_NEVER_RAN],
                "last_computed_at": None,
            }
            continue
        env = json.loads(path.read_text(encoding="utf-8"))
        reasons = []
        if env.get("enricher_version") != manifest.version:
            reasons.append(REASON_VERSION_CHANGED)
        if env.get("status") != "ok":
            reasons.append(REASON_LAST_RUN_FAILED)
        out[enricher_id] = {
            "last_status": env.get("status"),
            "output_version": env.get("enricher_version"),
            "reasons": reasons,
            "last_computed_at": env.get("computed_at"),
        }
    return out


def test_enrichment_stats_served_from_rows_judge_each_corpus_enricher_by_its_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _files_stats(APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _stats(missing)
    assert not missing.exists()

    ran = {e for e, r in files.items() if r["last_status"] == "ok"} - {"topic_similarity"}
    assert ran, files
    assert set(rows) == set(files) - {"topic_similarity"}
    for enricher_id in sorted(ran):
        r, f = rows[enricher_id], files[enricher_id]
        assert r["last_status"] == "ok" and r["output_version"] == f["output_version"], enricher_id
        assert [x for x in r["reasons"] if x != ARTIFACTS_NEWER] == [
            x for x in f["reasons"] if x != ARTIFACTS_NEWER
        ], enricher_id
        assert r["last_computed_at"] and f["last_computed_at"]
    if "topic_theme_clusters" in ran:  # a known manifest only with Common installed
        r, f = rows["topic_theme_clusters"], files["topic_theme_clusters"]
        assert r["last_computed_at"] == f["last_computed_at"]


def test_the_storyline_file_from_rows_is_its_envelope_over_the_published_storylines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The storyline groupings file, which the import keeps as the cluster build: served from rows
    it is the file's envelope (what /enrichment/stats judges topic_theme_clusters by) over the
    published storylines, in the file's order with their members in the file's order."""
    import json

    from podcast_scraper.server.corpus_access import load_json_artifact, STORYLINES_RELPATH
    from tests._corpus_rows import corpus_rows_settled

    on_disk = json.loads((APP_VALIDATION_CORPUS / STORYLINES_RELPATH).read_text(encoding="utf-8"))
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    missing = tmp_path / "no-corpus-here"
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        served = load_json_artifact(missing, STORYLINES_RELPATH)
    assert not missing.exists()
    assert served is not None
    assert {k: v for k, v in served.items() if k != "data"} == {
        k: v for k, v in on_disk.items() if k != "data"
    }

    def shape(doc: Dict[str, Any]) -> list:
        return [
            (
                c["graph_compound_parent_id"],
                c["canonical_label"],
                [m["topic_id"] for m in c["members"]],
            )
            for c in doc["clusters"]
        ]

    assert shape(served["data"]) == shape(on_disk["data"])
    assert served["data"]["cluster_count"] == on_disk["data"]["cluster_count"]


def test_the_storyline_file_from_rows_serves_no_registry_and_no_registry_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RFC-138 (database's audit, leak 1): the registry is the clusterer's working state over
    every audience (a review-only storyline's name, topics and episodes), its health the run's
    vanished ids; the document served the public MCP and creators both, and nothing reads either
    from it (the enricher reads its own file). The admin keeps them in cluster_builds."""
    from sqlalchemy import create_engine, select, update

    from podcast_scraper import perf_cache
    from podcast_scraper.db.importers.corpus_groupings import STORYLINES
    from podcast_scraper.db.schema import cluster_builds
    from podcast_scraper.server.corpus_access import load_json_artifact, STORYLINES_RELPATH
    from tests._corpus_rows import corpus_rows_settled
    from tests._database import worker_database_url

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    url = worker_database_url()
    assert url
    engine = create_engine(url)
    published = cluster_builds.c.state == "published"
    secret = {"entries": {"thc:secret-show-topic": {"name": "Secret show topic"}}}
    try:
        with engine.begin() as conn:
            before = conn.execute(
                select(
                    cluster_builds.c.build_id,
                    cluster_builds.c.registry_state,
                    cluster_builds.c.stats,
                ).where(published)
            ).one()
            stats = dict(before.stats)
            stats[STORYLINES] = {
                **stats[STORYLINES],
                "registry_health": {"vanished": ["thc:secret-show-topic"]},
            }
            conn.execute(
                update(cluster_builds)
                .where(cluster_builds.c.build_id == before.build_id)
                .values(registry_state=secret, stats=stats)
            )
        perf_cache.clear()
        monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
        with corpus_rows_settled():
            served = load_json_artifact(tmp_path / "no-corpus-here", STORYLINES_RELPATH)
        assert served is not None and served["data"]["clusters"]
        assert "registry" not in served["data"] and "registry_health" not in served["data"]
        assert "secret" not in repr(served)
    finally:
        with engine.begin() as conn:
            conn.execute(
                update(cluster_builds)
                .where(cluster_builds.c.build_id == before.build_id)
                .values(registry_state=before.registry_state, stats=before.stats)
            )
        engine.dispose()
        perf_cache.clear()
