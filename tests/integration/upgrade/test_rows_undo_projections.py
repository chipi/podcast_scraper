"""The receipts undo after a projections build: an entity the apply inserted is counted by the
build, so restoring the receipts must drop the projection builds and build them again (2026-12-18:
0073's undo on a copy of c_mv_b failed on ``entity_type_counts_entity_fkey``)."""

from __future__ import annotations

from typing import Iterator

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import Engine

from podcast_scraper.db import projections
from podcast_scraper.db.corpus_entities import entity_row
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_revision,
    entities,
    projection_builds,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowContext,
    RowMigration,
    RowResult,
    run_migration,
    undo_migration,
)
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_graph import Corpus
from tests.unit.podcast_scraper.db.test_db_projections import article

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

MINTED = "person:minted-by-the-apply"


class MintAnEntity(RowMigration):
    """Inserts one person and names it on every item, as 0073 mints a reviewed name."""

    id = "9102_test_mint_an_entity"
    to_version = "9.1.2"

    def apply_rows(self, ctx: RowContext) -> RowResult:
        key = ctx.rows.insert("entities", {**entity_row(MINTED, "Minted"), "canonical_id": None})
        ctx.rows.update("entities", key, {"canonical_id": key["entity_id"]})
        items = ctx.conn.execute(
            select(content_items.c.item_id, content_items.c.published_at)
        ).all()
        for item, published in items:
            ctx.rows.insert(
                "item_entities",
                {
                    "item_id": item,
                    "entity_id": key["entity_id"],
                    "role": "mentions",
                    "published_at": published,
                    "content_type": "news_article",
                },
                item=item,
            )
        return RowResult(item_ids={i for i, _ in items}, message="minted")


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


def _builds(engine: Engine) -> list[tuple[int, str]]:
    with engine.connect() as c:
        return [
            (int(r[0]), str(r[1]))
            for r in c.execute(
                select(projection_builds.c.build_id, projection_builds.c.state).order_by(
                    projection_builds.c.build_id
                )
            )
        ]


def _counted(engine: Engine, build_id: int) -> int:
    with engine.connect() as c:
        return int(
            c.execute(
                text(
                    "select count(*) from corpus.entity_type_counts t join corpus.entities e"
                    " using (entity_id) where e.natural_id = :n and t.build_id = :b"
                ),
                {"n": MINTED, "b": build_id},
            ).scalar_one()
        )


def _seed_and_apply(engine: Engine, migrator: Engine) -> int:
    with engine.begin() as c:
        article(Corpus(c), "a")
        projections.build_in(c)
    run_migration(migrator, MintAnEntity(), options={})
    with engine.begin() as c:
        built = projections.build_in(c).build_id
    assert _counted(engine, built) > 0
    return built


def test_undo_after_a_projections_build_restores_the_receipts_and_rebuilds(
    engine: Engine, migrator: Engine
) -> None:
    built = _seed_and_apply(engine, migrator)
    undo_migration(migrator, MintAnEntity.id)
    with engine.connect() as c:
        assert (
            c.execute(select(entities.c.entity_id).where(entities.c.natural_id == MINTED)).all()
            == []
        )
        inputs_now = projections.inputs_now(c)
        published = c.execute(
            select(projection_builds.c.build_id, projection_builds.c.inputs).where(
                projection_builds.c.state == "published"
            )
        ).one()
    assert published.build_id > built
    assert _builds(engine) == [(published.build_id, "published")]
    assert published.inputs == inputs_now


def test_a_dry_run_undo_after_a_projections_build_changes_nothing(
    engine: Engine, migrator: Engine
) -> None:
    built = _seed_and_apply(engine, migrator)
    builds = _builds(engine)
    undo_migration(migrator, MintAnEntity.id, dry_run=True)
    assert _builds(engine) == builds
    assert _counted(engine, built) > 0


def test_an_undo_with_no_projections_built_builds_none(engine: Engine, migrator: Engine) -> None:
    with engine.begin() as c:
        article(Corpus(c), "a")
    run_migration(migrator, MintAnEntity(), options={})
    undo_migration(migrator, MintAnEntity.id)
    assert _builds(engine) == []
