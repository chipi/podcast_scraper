"""0078: each news item states its source's stored title, on rows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import Engine

from podcast_scraper.db.corpus_rows import item_row
from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_migrations,
    corpus_revision,
    migration_receipts,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0078_news_items_source_title as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
)
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_corpus_rows import _news
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

HN, MEDUZA = "source:hn0000000000000000", "source:meduza00000000000"
FEED_ATTRS = {"feed_url": "https://hn.algolia.com/api/v1/search_by_date", "transport": "hn"}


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


# one news item: (number, source natural id, its stored source_attrs title, served)
Seed = Tuple[int, str, Optional[str], bool]


def _seed(engine: Engine, items: List[Seed]) -> Dict[int, str]:
    """Hacker News and Meduza as news sources, one podcast source with one episode, and the news
    items; ``{number: natural id}``."""
    ids: Dict[int, str] = {}
    with engine.begin() as c:
        source_ids = {
            natural_id: c.execute(
                sources.insert()
                .values(
                    natural_id=natural_id,
                    content_type="news_article",
                    title=title,
                    type_attrs=FEED_ATTRS if natural_id == HN else {},
                )
                .returning(sources.c.source_id)
            ).scalar_one()
            for natural_id, title in ((HN, "Hacker News"), (MEDUZA, "Meduza"))
        }
        feed = "https://pod.example/feed.xml"
        ensure_source(c, {"feed": {"feed_id": generate_feed_id(feed), "title": "A Show"}})
        for n, source, title, served in items:
            fields: Dict[str, Any] = {
                "item_id": f"item:news_article:{n:04d}",
                "source_id": source,
                "url": f"https://site{n}.example/a/{n}",
            }
            if not served:
                fields["serveable"] = "none"
            row = item_row(_news(**fields))
            attrs: Dict[str, Any] = {"language": "en", "type_attrs": {"kept": n}}
            if title is not None:
                attrs["title"] = title
            c.execute(
                content_items.insert().values(
                    **row, source_id=source_ids[source], source_attrs=attrs
                )
            )
            ids[n] = row["natural_id"]
    return ids


def _list(tmp_path: Path, entries: List[Tuple[str, str, str]]) -> Path:
    path = tmp_path / "0078.json"
    doc = {
        "migration": m.MIGRATION_ID,
        "items": [{"item": i, "source": s, "title": t} for i, s, t in entries],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _attrs(engine: Engine) -> Dict[str, Dict[str, Any]]:
    with engine.connect() as c:
        rows = c.execute(select(content_items.c.natural_id, content_items.c.source_attrs)).all()
    return {r[0]: dict(r[1]) for r in rows}


def _state(engine: Engine) -> Tuple[Any, ...]:
    """Everything 0078 may not touch besides the items' titles: sources, and every item's other
    columns."""
    with engine.connect() as c:
        srcs = c.execute(select(sources).order_by(sources.c.source_id)).all()
        items = c.execute(select(content_items).order_by(content_items.c.item_id)).mappings().all()
    rest = [
        {
            **{k: v for k, v in row.items() if k != "source_attrs"},
            "attrs": {k: v for k, v in row["source_attrs"].items() if k != "title"},
        }
        for row in items
    ]
    return tuple(map(tuple, srcs)), json.dumps(rest, default=str, sort_keys=True)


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


def _revision(engine: Engine) -> int:
    with engine.connect() as c:
        return int(c.execute(select(corpus_revision.c.revision)).scalar_one())


def _run(migrator: Engine, list_file: Path, **kw: Any) -> Any:
    migration = m.NewsItemsSourceTitleMigration()
    migration.list_file = list_file
    return run_migration(migrator, migration, options={}, **kw)


SEEDS: List[Seed] = [
    (1, HN, "github.com", True),
    (2, HN, "openai.com", True),
    (3, HN, "github.com", False),
    (4, HN, "Hacker News", True),
    (5, MEDUZA, "Meduza", True),
    (6, HN, None, True),
]


def _wrong(ids: Dict[int, str]) -> List[Tuple[str, str, str]]:
    return [(ids[n], HN, "Hacker News") for n in (1, 2, 3, 6)]


def test_each_listed_news_item_gets_its_sources_title_and_nothing_else_moves(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine, SEEDS)
    before_attrs, before_state, revision = _attrs(engine), _state(engine), _revision(engine)
    outcome = _run(migrator, _list(tmp_path, _wrong(ids)))
    after = _attrs(engine)
    for n in (1, 2, 3, 6):
        assert after[ids[n]]["title"] == "Hacker News"
        assert {k: v for k, v in after[ids[n]].items() if k != "title"} == {
            k: v for k, v in before_attrs[ids[n]].items() if k != "title"
        }
    for n in (4, 5):
        assert after[ids[n]] == before_attrs[ids[n]]
    podcast = [k for k in after if not k.startswith("item:news_article:")]
    assert all(after[k] == before_attrs[k] for k in podcast)
    assert _state(engine) == before_state
    counts = outcome.result["counts"]
    assert (counts["selected"], counts["written"], counts["served"]) == (4, 4, 3)
    assert outcome.receipts == 4 and _receipts(engine) == 4
    assert _revision(engine) == revision + 1
    assert outcome.result["verify"]["ok"] is True


def test_the_message_names_the_sha256_of_the_list_it_applied(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine, SEEDS)
    list_file = _list(tmp_path, _wrong(ids))
    sha = hashlib.sha256(list_file.read_bytes()).hexdigest()
    outcome = _run(migrator, list_file)
    assert f"{list_file.name} sha256 {sha}" in outcome.result["message"]


@pytest.mark.parametrize(
    "change",
    ["missing", "extra", "title"],
)
def test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, change: str
) -> None:
    ids = _seed(engine, SEEDS)
    entries = _wrong(ids)
    if change == "missing":
        entries = entries[1:]
    elif change == "extra":
        entries.append((ids[4], HN, "Hacker News"))
    else:
        entries[0] = (ids[1], HN, "HN")
    before, revision = _attrs(engine), _revision(engine)
    with pytest.raises(RowsRefused, match="list"):
        _run(migrator, _list(tmp_path, entries))
    assert _attrs(engine) == before
    assert _receipts(engine) == 0 and _revision(engine) == revision


def test_the_dry_run_writes_nothing_and_counts_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine, SEEDS)
    before = _attrs(engine)
    outcome = _run(migrator, _list(tmp_path, _wrong(ids)), dry_run=True)
    assert outcome.result["counts"]["written"] == 4
    assert _attrs(engine) == before


def test_a_second_apply_is_refused_and_undo_then_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    ids = _seed(engine, SEEDS)
    path = _list(tmp_path, _wrong(ids))
    before = _attrs(engine)
    _run(migrator, path)
    applied = _attrs(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, path)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == 4
    assert _attrs(engine) == before
    _run(migrator, path)
    assert _attrs(engine) == applied


def _applied(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> Tuple[m.NewsItemsSourceTitleMigration, Dict[int, str]]:
    ids = _seed(engine, SEEDS)
    migration = m.NewsItemsSourceTitleMigration()
    migration.list_file = _list(tmp_path, _wrong(ids))
    run_migration(migrator, migration, options={})
    return migration, ids


def _set_attrs(engine: Engine, natural_id: str, **changes: Any) -> None:
    with engine.begin() as c:
        attrs = dict(
            c.execute(
                select(content_items.c.source_attrs).where(content_items.c.natural_id == natural_id)
            ).scalar_one()
        )
        attrs.update(changes)
        c.execute(
            content_items.update()
            .where(content_items.c.natural_id == natural_id)
            .values(source_attrs=attrs)
        )


def _verify(engine: Engine, migration: m.NewsItemsSourceTitleMigration) -> Tuple[bool, str]:
    with engine.connect() as c:
        return migration.verify_rows(c)


def test_verify_fails_naming_a_written_item_no_longer_as_written(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    migration, ids = _applied(engine, migrator, tmp_path)
    assert _verify(engine, migration)[0] is True
    _set_attrs(engine, ids[2], language="de")
    ok, message = _verify(engine, migration)
    assert ok is False
    assert message.startswith("1 item(s) not as written")


def test_verify_fails_counting_an_unlisted_news_item_that_states_another_title(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    migration, ids = _applied(engine, migrator, tmp_path)
    _set_attrs(engine, ids[5], title="meduza.io")
    ok, message = _verify(engine, migration)
    assert ok is False
    assert message == "1 news item(s) still state a title not their source's"


def test_verify_fails_naming_a_source_whose_newest_served_item_merges_another_title(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    migration, ids = _applied(engine, migrator, tmp_path)
    with engine.begin() as c:
        c.execute(
            content_items.update()
            .where(content_items.c.natural_id == ids[4])
            .values(content_type="podcast_episode", published_at=func.now())
        )
    _set_attrs(engine, ids[4], title="Another Title")
    ok, message = _verify(engine, migration)
    assert ok is False
    assert message.endswith("its items merge to 'Another Title', not 'Hacker News'")


def test_the_shipped_list_is_well_formed() -> None:
    entries = m.load_list()
    assert len(entries) == 331
    assert {(source, title) for source, title in entries.values()} == {
        ("source:a8c3140f4b866cb9bc76", "Hacker News")
    }
