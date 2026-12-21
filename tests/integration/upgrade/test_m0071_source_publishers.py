"""0071: each stored source's ``publisher_id``, from the publisher registry, on rows."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pytest
import yaml
from sqlalchemy import create_engine, func, select, update
from sqlalchemy.engine import Engine

from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import (
    corpus_metadata,
    corpus_migrations,
    corpus_revision,
    entities,
    migration_receipts,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.publishers import ENV_PATH
from podcast_scraper.upgrade.migrations import m0071_source_publishers as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
)
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

FEEDS = ["https://a.example/feed.xml", "https://b.example/feed.xml", "https://c.example/feed.xml"]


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


def _seed(engine: Engine, orgs: List[str]) -> List[str]:
    """Three podcast sources and an org entity per ``orgs``; the sources' natural ids."""
    ids: List[str] = []
    with engine.begin() as c:
        for n, feed in enumerate(FEEDS):
            doc = {"feed": {"feed_id": generate_feed_id(feed), "title": f"Show {n}"}}
            source_id = ensure_source(c, doc)
            ids.append(
                c.execute(
                    select(sources.c.natural_id).where(sources.c.source_id == source_id)
                ).scalar_one()
            )
        for org in orgs:
            entity_id = c.execute(
                entities.insert()
                .values(
                    natural_id=org,
                    type="org",
                    label=org,
                    normalized_label=org,
                    canonical_id=0,
                )
                .returning(entities.c.entity_id)
            ).scalar_one()
            c.execute(
                update(entities)
                .where(entities.c.entity_id == entity_id)
                .values(canonical_id=entity_id)
            )
    return ids


def _registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: Dict[str, List[str]]) -> Path:
    """A registry file naming ``{org id: [source natural ids]}``, in use through the env."""
    path = tmp_path / "publishers.yaml"
    doc = {
        "publishers": [
            {"id": org, "name": org.split(":", 1)[1].title(), "sources": list(srcs)}
            for org, srcs in named.items()
        ]
    }
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    monkeypatch.setenv(ENV_PATH, str(path))
    return path


def _publishers(engine: Engine) -> Dict[str, Optional[str]]:
    """Each source's publisher, as its entity's natural id."""
    with engine.connect() as c:
        rows = c.execute(
            select(sources.c.natural_id, entities.c.natural_id)
            .select_from(
                sources.outerjoin(entities, entities.c.entity_id == sources.c.publisher_id)
            )
            .order_by(sources.c.natural_id)
        ).all()
    return {r[0]: r[1] for r in rows}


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
    return run_migration(migrator, m.SourcePublishersMigration(), options={}, **kw)


def test_each_source_the_registry_names_gets_its_publishers_entity(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b, c = _seed(engine, ["org:acme", "org:bolt"])
    path = _registry(tmp_path, monkeypatch, {"org:acme": [a], "org:bolt": [b]})
    outcome = _run(migrator)
    assert _publishers(engine) == {a: "org:acme", b: "org:bolt", c: None}
    counts = outcome.result["counts"]
    assert (counts["sources"], counts["named_by_registry"], counts["set"]) == (3, 2, 2)
    assert (counts["cleared"], counts["unchanged"], counts["no_entity_row"]) == (0, 1, 0)
    assert outcome.receipts == 2 and _receipts(engine) == 2
    assert outcome.result["verify"]["ok"] is True
    assert m.registry_sha256(path) in outcome.result["message"]


def test_a_publisher_with_no_entity_row_stays_null_and_is_named(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b, _c = _seed(engine, ["org:acme"])
    _registry(tmp_path, monkeypatch, {"org:acme": [a], "org:ghost": [b]})
    outcome = _run(migrator)
    assert _publishers(engine)[b] is None
    assert outcome.result["counts"]["no_entity_row"] == 1
    assert "org:ghost" in outcome.result["message"]
    with engine.connect() as conn:
        assert (
            conn.execute(
                select(func.count()).where(entities.c.natural_id == "org:ghost")
            ).scalar_one()
            == 0
        )


def test_a_source_the_registry_does_not_name_is_cleared(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b, _c = _seed(engine, ["org:acme"])
    with engine.begin() as conn:
        acme = conn.execute(
            select(entities.c.entity_id).where(entities.c.natural_id == "org:acme")
        ).scalar_one()
        conn.execute(update(sources).where(sources.c.natural_id == b).values(publisher_id=acme))
    _registry(tmp_path, monkeypatch, {"org:acme": [a]})
    outcome = _run(migrator)
    assert _publishers(engine)[b] is None
    assert outcome.result["counts"]["cleared"] == 1


def test_a_registry_that_names_no_stored_source_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard against the shipped example registry on prod: it would pass vacuously."""
    _seed(engine, ["org:acme"])
    _registry(tmp_path, monkeypatch, {"org:acme": ["source:not-here"]})
    before = _publishers(engine)
    with pytest.raises(RowsRefused, match="names none of the 3 stored sources"):
        _run(migrator)
    assert _publishers(engine) == before


def test_a_dry_run_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, _b, _c = _seed(engine, ["org:acme"])
    _registry(tmp_path, monkeypatch, {"org:acme": [a]})
    before = _publishers(engine)
    outcome = _run(migrator, dry_run=True)
    assert outcome.result["counts"]["set"] == 1
    assert _publishers(engine) == before


def test_a_second_apply_is_refused_and_undo_then_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b, _c = _seed(engine, ["org:acme", "org:bolt"])
    _registry(tmp_path, monkeypatch, {"org:acme": [a], "org:bolt": [b]})
    before = _publishers(engine)
    _run(migrator)
    applied = _publishers(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == 2
    assert _publishers(engine) == before
    _run(migrator)
    assert _publishers(engine) == applied
