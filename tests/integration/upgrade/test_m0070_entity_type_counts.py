"""0070: the published projection build's counts per source type, on rows (RFC-139 §Rollout)."""

from __future__ import annotations

from typing import Any, Iterator, Optional

import pytest
from sqlalchemy import create_engine, delete, func, select, update
from sqlalchemy.engine import Engine

from podcast_scraper.db import projections
from podcast_scraper.db.schema import (
    corpus_metadata,
    corpus_migrations,
    corpus_revision,
    entity_item_counts,
    entity_type_counts,
    migration_receipts,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0070_entity_type_counts as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
    VerifyFailed,
)
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_graph import Corpus
from tests.unit.podcast_scraper.db.test_db_projections import article

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

Row = tuple[int, str, int, int]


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


def _rows(engine: Engine, build_id: Optional[int] = None) -> set[Row]:
    statement = select(
        entity_type_counts.c.entity_id,
        entity_type_counts.c.content_type,
        entity_type_counts.c["items"],
        entity_type_counts.c.insights,
    )
    if build_id is not None:
        statement = statement.where(entity_type_counts.c.build_id == build_id)
    with engine.connect() as c:
        return {(r[0], r[1], r[2], r[3]) for r in c.execute(statement)}


def _seed(engine: Engine, *, typed: bool = False) -> tuple[int, set[Row]]:
    """A published build over two podcast episodes and an article, as the code before 0035 made it
    (no type rows) unless ``typed``; its build id and the per-type rows the build counts."""
    with engine.begin() as c:
        corpus = Corpus(c)
        item, doc = article(corpus, "a")
        corpus.mention(item, "topic:ai-2")
        corpus.insight("a1", (item, doc), 0, about=["topic:ai"])
        build_id = projections.build_in(c).build_id
    want = _rows(engine, build_id)
    assert {r[1] for r in want} == {"podcast_episode", "news_article"}
    if not typed:
        with engine.begin() as c:
            c.execute(delete(entity_type_counts).where(entity_type_counts.c.build_id == build_id))
    return build_id, want


def _receipts(engine: Engine) -> int:
    with engine.connect() as c:
        return int(
            c.execute(
                select(func.count())
                .select_from(
                    migration_receipts.join(
                        corpus_migrations,
                        corpus_migrations.c.migration_id == migration_receipts.c.migration_id,
                    )
                )
                .where(corpus_migrations.c.natural_id == m.MIGRATION_ID)
            ).scalar_one()
        )


def _run(migrator: Engine, **kw: Any) -> Any:
    return run_migration(migrator, m.EntityTypeCountsMigration(), options={}, **kw)


def test_it_is_numbered_and_versioned_as_the_record_says() -> None:
    migration = m.EntityTypeCountsMigration()
    assert (migration.id, migration.to_version) == ("0070_entity_type_counts", "2.8.20")


def test_a_build_without_type_rows_gets_exactly_the_builds_per_type_rows(
    engine: Engine, migrator: Engine
) -> None:
    build_id, want = _seed(engine)
    assert _rows(engine) == set()
    outcome = _run(migrator)
    assert _rows(engine) == want
    counts = outcome.result["counts"]
    assert (counts["inserted"], counts["unchanged"]) == (len(want), 0)
    assert counts["entities"] == len({r[0] for r in want})
    assert counts["rows_podcast_episode"] + counts["rows_news_article"] == len(want)
    assert counts["rows_news_article"] >= 1
    assert outcome.receipts == len(want) == _receipts(engine)
    assert outcome.result["verify"]["ok"] is True
    with engine.connect() as c:
        built = c.execute(select(entity_type_counts.c.build_id).distinct()).scalars().all()
    assert built == [build_id]


def test_undo_removes_what_the_apply_inserted(engine: Engine, migrator: Engine) -> None:
    _seed(engine)
    _run(migrator)
    undone = undo_migration(migrator, m.MIGRATION_ID)
    assert undone.receipts > 0
    assert _rows(engine) == set()


def test_undo_beside_the_builds_own_rows_removes_only_the_inserted_one(
    engine: Engine, migrator: Engine
) -> None:
    """On prod the build writes the type rows itself, so an undo must leave those and take only
    what 0070 inserted (step 8 reviewer, 2026-12-19: the undo test above cannot fail that way)."""
    build_id, want = _seed(engine, typed=True)
    gone = sorted(want)[0]
    with engine.begin() as c:
        c.execute(
            delete(entity_type_counts).where(
                entity_type_counts.c.entity_id == gone[0],
                entity_type_counts.c.content_type == gone[1],
            )
        )
    assert _run(migrator).receipts == 1
    undone = undo_migration(migrator, m.MIGRATION_ID)
    assert undone.receipts == 1
    assert _rows(engine, build_id) == want - {gone}


def test_a_second_apply_is_refused_and_writes_nothing(engine: Engine, migrator: Engine) -> None:
    _, want = _seed(engine)
    _run(migrator)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator)
    assert _rows(engine) == want


def test_a_build_the_new_code_made_has_every_row_and_nothing_is_written(
    engine: Engine, migrator: Engine
) -> None:
    _, want = _seed(engine, typed=True)
    outcome = _run(migrator)
    counts = outcome.result["counts"]
    assert (counts["inserted"], counts["unchanged"]) == (0, len(want))
    assert outcome.receipts == 0
    assert _rows(engine) == want


def test_only_the_missing_rows_are_inserted_and_a_present_one_is_never_changed(
    engine: Engine, migrator: Engine
) -> None:
    build_id, want = _seed(engine, typed=True)
    gone = sorted(want)[0]
    kept = sorted(want)[1]
    with engine.begin() as c:
        c.execute(
            delete(entity_type_counts).where(
                entity_type_counts.c.entity_id == gone[0],
                entity_type_counts.c.content_type == gone[1],
            )
        )
    outcome = _run(migrator)
    counts = outcome.result["counts"]
    assert (counts["inserted"], counts["unchanged"]) == (1, len(want) - 1)
    assert outcome.receipts == 1
    assert _rows(engine, build_id) == want
    assert kept in _rows(engine)


def test_with_no_published_build_nothing_is_written(engine: Engine, migrator: Engine) -> None:
    with engine.begin() as c:
        Corpus(c)
    outcome = _run(migrator)
    assert outcome.receipts == 0
    assert outcome.result["counts"]["inserted"] == 0
    assert _rows(engine) == set()


def test_only_the_published_builds_rows_are_written(engine: Engine, migrator: Engine) -> None:
    first, _ = _seed(engine)
    with engine.begin() as c:
        second = projections.build_in(c).build_id
        c.execute(delete(entity_type_counts).where(entity_type_counts.c.build_id == second))
    _run(migrator)
    assert _rows(engine, first) == set()
    assert _rows(engine, second) != set()
    with engine.connect() as c:
        assert projections.graph_build_id(c) == second


def test_a_type_row_whose_sum_disagrees_makes_verify_fail(engine: Engine) -> None:
    _, want = _seed(engine, typed=True)
    victim = sorted(want)[0]
    with engine.begin() as c:
        c.execute(
            update(entity_type_counts)
            .where(
                entity_type_counts.c.entity_id == victim[0],
                entity_type_counts.c.content_type == victim[1],
            )
            .values(items=entity_type_counts.c["items"] + 1)
        )
    with engine.connect() as c:
        ok, message = m.EntityTypeCountsMigration().verify_rows(c)
    assert ok is False and "sum" in message


def test_a_type_row_for_an_entity_with_no_counts_row_makes_verify_fail(engine: Engine) -> None:
    _, want = _seed(engine, typed=True)
    victim = sorted(want)[0][0]
    with engine.begin() as c:
        c.execute(entity_item_counts.delete().where(entity_item_counts.c.entity_id == victim))
    with engine.connect() as c:
        ok, message = m.EntityTypeCountsMigration().verify_rows(c)
    assert ok is False and "no counts row" in message


def test_a_counts_row_the_build_does_not_agree_with_fails_the_run_and_rolls_it_back(
    engine: Engine, migrator: Engine
) -> None:
    """The corpus moved since the build: the live counts are not the build's (here, a counts row
    edited), so the type rows do not sum to it and the apply is not committed."""
    _seed(engine)
    with engine.begin() as c:
        c.execute(update(entity_item_counts).values(items=entity_item_counts.c["items"] + 1))
    with pytest.raises(VerifyFailed):
        _run(migrator)
    assert _rows(engine) == set()


def test_a_build_behind_the_corpus_is_refused_before_anything_is_written(
    engine: Engine, migrator: Engine
) -> None:
    """The published build was made before the corpus moved (database, 2026-12-12: on c0069_base
    build 9 was at revision 692, the corpus at 698): the type rows would come from a newer corpus
    than its totals, so the run refuses up front and says to build the projections first."""
    _seed(engine)
    with engine.begin() as c:
        c.execute(corpus_revision.update().values(revision=corpus_revision.c.revision + 1))
    with pytest.raises(RowsRefused, match="build the projections first"):
        _run(migrator)
    assert _rows(engine) == set()
    assert _receipts(engine) == 0


def test_a_build_made_after_the_corpus_moved_is_current_again(
    engine: Engine, migrator: Engine
) -> None:
    """The refusal's remedy works: a fresh build from the moved corpus is current, and the run
    writes its rows."""
    _seed(engine)
    with engine.begin() as c:
        c.execute(corpus_revision.update().values(revision=corpus_revision.c.revision + 1))
        fresh = projections.build_in(c).build_id
        c.execute(delete(entity_type_counts).where(entity_type_counts.c.build_id == fresh))
    outcome = _run(migrator)
    assert outcome.result["counts"]["inserted"] == len(_rows(engine, fresh)) > 0


def test_a_verify_on_a_healthy_build_reports_its_numbers(engine: Engine) -> None:
    _, want = _seed(engine, typed=True)
    with engine.connect() as c:
        ok, message = m.EntityTypeCountsMigration().verify_rows(c)
    assert ok is True
    assert str(len({r[0] for r in want})) in message
