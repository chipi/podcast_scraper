"""0095: each insight's ``grounding_confidence`` is the max ``nli_score`` of the support rows it has
now, and an ungrounded insight has none (batch 4, after A7; record
``docs/changes/0095_grounding_confidence_from_support.md``).

It reads 0089's stored scores, so it runs only once 0089 is applied. A grounded insight whose value
differs from the max of its scored rows gets the max; an ungrounded insight with a value gets
NULL. Nothing else is written."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, Iterator

import pytest
from sqlalchemy import create_engine, func, insert, select
from sqlalchemy.engine import Engine

from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_revision,
    documents,
    evidence,
    insight_support,
    insights,
    migration_receipts,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import (
    m0089_insight_support_nli_score as m89,
    m0095_grounding_confidence_from_support as m,
)
from podcast_scraper.upgrade.rows import migrator_engine, RowsRefused, run_migration, undo_migration
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

PUBLISHED = dt.datetime(2026, 3, 1, 12, 0, tzinfo=dt.timezone.utc)
#: name: (grounded, stored grounding_confidence, {quote: nli_score}).
INSIGHTS: Dict[str, Any] = {
    "stale": (True, 0.9, {"s1": 0.8, "s2": 0.7}),
    "kept": (True, 0.6, {"k1": 0.6, "k2": 0.5}),
    "ungrounded": (False, 0.75, {}),
    "none": (True, None, {}),
}


@pytest.fixture
def engine(url: str) -> Iterator[Engine]:  # noqa: F811
    eng = create_engine(normalize_url(url))
    yield eng
    with eng.begin() as c:
        for table in reversed(corpus_metadata.sorted_tables):
            if table is corpus_revision:
                c.execute(corpus_revision.update().values(revision=0))
            else:
                c.execute(table.delete())
    eng.dispose()


@pytest.fixture
def migrator(engine: Engine) -> Iterator[Engine]:
    made = migrator_engine(worker_database_url())
    yield made
    made.dispose()


@pytest.fixture
def world(engine: Engine, tmp_path: Path) -> Path:
    """One served episode with the insights of :data:`INSIGHTS`, and their GI file, whose edges
    carry the scores 0089 stores. Returns the corpus directory."""
    with engine.begin() as c:
        source = ensure_source(
            c, {"feed": {"feed_id": generate_feed_id("https://b.example/f.xml"), "title": "Show"}}
        )
        item = c.execute(
            insert(content_items)
            .values(
                natural_id="ep95",
                slug="ep95-slug",
                source_id=source,
                external_item_id="ext-95",
                content_type="podcast_episode",
                title="Episode 95",
                published_at=PUBLISHED,
            )
            .returning(content_items.c.item_id)
        ).scalar_one()
        doc = c.execute(
            insert(documents)
            .values(
                item_id=item,
                kind="transcript",
                variant="adfree",
                version=1,
                change_kind="created",
                body_sha256="0" * 64,
            )
            .returning(documents.c.document_id)
        ).scalar_one()
        for rank, (name, (grounded, stored, quotes)) in enumerate(INSIGHTS.items()):
            insight_id = c.execute(
                insert(insights)
                .values(
                    natural_id=f"insight:{name}",
                    item_id=item,
                    document_id=doc,
                    insight_type="claim",
                    rank=rank,
                    routing_tag="surface",
                    grounded=grounded,
                    text_origin="authored",
                    text=f"insight {name}",
                    grounding_confidence=stored,
                )
                .returning(insights.c.insight_id)
            ).scalar_one()
            for ord_, quote in enumerate(quotes):
                ev = c.execute(
                    insert(evidence)
                    .values(
                        natural_id=f"quote:{quote}",
                        item_id=item,
                        document_id=doc,
                        start_seq=0,
                        start_offset=0,
                        end_seq=0,
                        end_offset=5,
                        text=f"quote {quote}",
                    )
                    .returning(evidence.c.evidence_id)
                ).scalar_one()
                c.execute(
                    insert(insight_support).values(insight_id=insight_id, evidence_id=ev, ord=ord_)
                )
    path = tmp_path / "feeds" / "f" / "run_1" / "metadata" / "ep95.gi.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    edges = [
        {
            "type": "SUPPORTED_BY",
            "from": f"insight:{name}",
            "to": f"quote:{quote}",
            "properties": {"nli_score": score},
        }
        for name, (_g, _s, quotes) in INSIGHTS.items()
        for quote, score in quotes.items()
    ]
    path.write_text(json.dumps({"schema_version": "4.0", "nodes": [], "edges": edges}))
    return tmp_path


def _apply_0089(migrator: Engine, root: Path) -> None:
    run_migration(
        migrator, m89.InsightSupportNliScoreMigration(), options={"corpus_dir": str(root)}
    )


def _values(engine: Engine) -> Dict[str, Any]:
    with engine.connect() as c:
        rows = c.execute(
            select(insights.c.natural_id, insights.c.grounded, insights.c.grounding_confidence)
        ).all()
    return {r.natural_id.split(":", 1)[1]: (r.grounded, r.grounding_confidence) for r in rows}


def _receipts(engine: Engine) -> int:
    with engine.connect() as c:
        return int(c.execute(select(func.count()).select_from(migration_receipts)).scalar_one())


def test_a_stale_value_gets_the_max_of_its_rows(
    engine: Engine, migrator: Engine, world: Path
) -> None:
    _apply_0089(migrator, world)
    out = run_migration(migrator, m.GroundingConfidenceFromSupportMigration())
    assert _values(engine)["stale"] == (True, pytest.approx(0.8, abs=1e-6))
    assert out.result["counts"]["lowered"] == 1
    assert out.result["counts"]["raised"] == 0


def test_an_ungrounded_value_is_emptied(engine: Engine, migrator: Engine, world: Path) -> None:
    _apply_0089(migrator, world)
    out = run_migration(migrator, m.GroundingConfidenceFromSupportMigration())
    assert _values(engine)["ungrounded"] == (False, None)
    assert out.result["counts"]["emptied"] == 1


def test_a_value_that_holds_the_max_is_not_written(
    engine: Engine, migrator: Engine, world: Path
) -> None:
    _apply_0089(migrator, world)
    before = _values(engine)
    receipts = _receipts(engine)
    out = run_migration(migrator, m.GroundingConfidenceFromSupportMigration())
    after = _values(engine)
    assert after["kept"] == before["kept"]
    assert after["none"] == before["none"] == (True, None)
    assert out.receipts == 2
    assert _receipts(engine) == receipts + 2


def test_verify_refuses_a_value_off_the_rule(engine: Engine, migrator: Engine, world: Path) -> None:
    _apply_0089(migrator, world)
    run_migration(migrator, m.GroundingConfidenceFromSupportMigration())
    check = m.GroundingConfidenceFromSupportMigration()
    with engine.connect() as c:
        assert check.verify_rows(c)[0]
    with engine.begin() as c:
        c.execute(
            insights.update()
            .where(insights.c.natural_id == "insight:kept")
            .values(grounding_confidence=0.3)
        )
    with engine.connect() as c:
        ok, message = check.verify_rows(c)
    assert ok is False and message.startswith("1 insight(s) off the rule")
    with engine.begin() as c:
        c.execute(
            insights.update()
            .where(insights.c.natural_id == "insight:ungrounded")
            .values(grounding_confidence=0.5)
        )
    with engine.connect() as c:
        ok, message = check.verify_rows(c)
    assert ok is False and message.startswith("2 insight(s) off the rule")


def test_undo_restores_the_values(engine: Engine, migrator: Engine, world: Path) -> None:
    _apply_0089(migrator, world)
    before = _values(engine)
    run_migration(migrator, m.GroundingConfidenceFromSupportMigration())
    assert _values(engine) != before
    undo_migration(migrator, m.MIGRATION_ID)
    assert _values(engine) == before


def test_a_second_apply_is_refused(engine: Engine, migrator: Engine, world: Path) -> None:
    _apply_0089(migrator, world)
    run_migration(migrator, m.GroundingConfidenceFromSupportMigration())
    after, receipts = _values(engine), _receipts(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        run_migration(migrator, m.GroundingConfidenceFromSupportMigration())
    assert _values(engine) == after
    assert _receipts(engine) == receipts


def test_it_refuses_without_0089_applied(engine: Engine, migrator: Engine, world: Path) -> None:
    before = _values(engine)
    with pytest.raises(ValueError, match="0089_insight_support_nli_score applied first"):
        run_migration(migrator, m.GroundingConfidenceFromSupportMigration())
    assert _values(engine) == before
