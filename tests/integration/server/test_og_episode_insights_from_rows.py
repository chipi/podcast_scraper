"""The episode OG card counts its insights from the item's rows, with the corpus dir absent.

The footer line ("N insights") used to read the episode's GI file by its relative path, which a
corpus served from rows does not have: the card showed no count.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, insert, select

from podcast_scraper.db.schema import documents, evidence, insight_support, insights
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.read_hooks import ReadHooks
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.og.build import build_og_model
from podcast_scraper.server.slugs import slug_for_row
from podcast_scraper.stage_hooks import PipelineHooks
from tests._database import worker_database_url
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _insights_held(item_id: int) -> int:
    """The item's insight rows: an installed insight stage's import writes some of its own."""
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    try:
        with engine.connect() as conn:
            return int(
                conn.execute(
                    select(func.count()).select_from(insights).where(insights.c.item_id == item_id)
                ).scalar_one()
            )
    finally:
        engine.dispose()


def _insights_written(item_id: int, count: int) -> None:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    try:
        with engine.begin() as conn:
            doc = conn.execute(
                select(documents.c.document_id)
                .where(documents.c.item_id == item_id)
                .order_by(documents.c.document_id)
                .limit(1)
            ).scalar_one()
            for rank in range(count):
                natural_id = f"insight:og-count-{rank}"
                insight_id = conn.execute(
                    insert(insights)
                    .values(
                        natural_id=natural_id,
                        item_id=item_id,
                        document_id=doc,
                        insight_type="claim",
                        rank=rank,
                        routing_tag="surface",
                        grounded=True,
                        text_origin="authored",
                        text=natural_id,
                    )
                    .returning(insights.c.insight_id)
                ).scalar_one()
                evidence_id = conn.execute(
                    insert(evidence)
                    .values(
                        natural_id=f"quote:{natural_id}",
                        item_id=item_id,
                        document_id=doc,
                        start_seq=0,
                        start_offset=0,
                        end_seq=0,
                        end_offset=5,
                        text=natural_id,
                    )
                    .returning(evidence.c.evidence_id)
                ).scalar_one()
                conn.execute(
                    insert(insight_support).values(
                        insight_id=insight_id, evidence_id=evidence_id, ord=0
                    )
                )
    finally:
        engine.dispose()


def test_an_episode_card_counts_the_insights_its_rows_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests._corpus_rows import corpus_rows_settled

    rows = catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    row = next(r for r in rows if r.gi_relative_path and r.item_id is not None)
    assert row.item_id is not None
    held = _insights_held(row.item_id)
    _insights_written(row.item_id, 3)
    missing = tmp_path / "no-corpus-here"
    # The insight stage is an installed owner's: a stand-in that adds the gi artifact kind and
    # shows every Insight node of the artifact it is given.
    shows_each = ReadHooks(
        name="stand-in",
        insights_from_gi=lambda gi, **_k: [n for n in gi["nodes"] if n["type"] == "Insight"],
    )
    stage = PipelineHooks(name="stand-in", artifact_kinds=(("gi", ".gi.json"),))
    with use_extensions([Extension(name="stand-in", read_hooks=shows_each, pipeline_hooks=stage)]):
        with corpus_rows_settled():
            model = build_og_model(missing, "episode", slug_for_row(row), with_art=False)
    assert model is not None
    assert f"{held + 3} insights" in (model.stats or ""), model.stats
    assert not missing.exists()
