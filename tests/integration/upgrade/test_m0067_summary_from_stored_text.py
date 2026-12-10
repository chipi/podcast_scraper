"""0067: one episode's summary, recovered from its own stored text (Workbench walk finding 3).

The stored text (``tests/fixtures/upgrade/m0067_stored_summary.txt``, byte-exact from the walk
clone) is a summary object that lost its ``"bullets": [`` key and was stored whole as the
episode's one bullet, its summary text and its short summary. Every path the migration can take:
recovered, a dry run, undo and re-apply, a different stored text, a missing item, a row already
recovered.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items, corpus_metadata, corpus_revision
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0067_summary_from_stored_text as m
from podcast_scraper.upgrade.rows import migrator_engine, RowsRefused, run_migration, undo_migration
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.search.test_rows_source import _REGISTRY, _write

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

STORED = (
    Path(__file__).resolve().parents[2] / "fixtures" / "upgrade" / "m0067_stored_summary.txt"
).read_text(encoding="utf-8")
STRINGS = [json.loads(s) for s in re.findall(r'"(?:[^"\\]|\\.)*"', STORED)]
SIX = [s.strip() for s in STRINGS[2:8]]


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


def _doc(guid: str, episode_id: str, summary: Dict[str, Any]) -> Dict[str, Any]:
    doc = _episode(guid=guid, episode_id=episode_id, title=f"Episode {episode_id}")
    doc["summary"] = summary
    return doc


def _broken(text: str = STORED) -> Dict[str, Any]:
    return {"bullets": [text], "raw_text": text, "short_summary": text}


def _good() -> Dict[str, Any]:
    return {
        "title": "A fine title",
        "bullets": ["One point.", "Two points."],
        "short_summary": "A paragraph.",
    }


def _corpus(engine: Engine, root: Path, docs: List[Dict[str, Any]]) -> None:
    for n, doc in enumerate(docs, 1):
        _write(root, f"000{n} - {doc['episode']['title']}", doc, body="Hello there. " * 20)
    with engine.begin() as c:
        import_corpus(c, root, registry=_REGISTRY)


def _attrs(engine: Engine) -> Dict[str, Dict[str, Any]]:
    with engine.connect() as c:
        return {
            str(r.natural_id): dict(r.type_attrs)
            for r in c.execute(select(content_items.c.natural_id, content_items.c.type_attrs))
        }


def _two(engine: Engine, root: Path, target: Dict[str, Any]) -> None:
    # An item's natural id is its episode id, which ingest makes the guid when there is one.
    _corpus(
        engine,
        root,
        [_doc(m.NATURAL_ID, m.NATURAL_ID, target), _doc("guid-other", "ep-2", _good())],
    )


def test_the_episode_gets_its_six_points_and_nothing_else_moves(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _two(engine, tmp_path / "corpus", _broken())
    before = _attrs(engine)
    assert before[m.NATURAL_ID]["summary_bullets"] == [STORED.strip()]
    outcome = run_migration(migrator, m.SummaryFromStoredTextMigration())
    after = _attrs(engine)
    mine = after[m.NATURAL_ID]
    assert mine["summary_bullets"] == SIX
    assert len(SIX) == 6 and all(b.endswith(".") for b in SIX)
    for gone in ("summary_title", "summary_text", "summary_short"):
        assert gone not in mine
    untouched = {k: v for k, v in before[m.NATURAL_ID].items() if k not in m.SUMMARY_KEYS}
    assert {k: v for k, v in mine.items() if k not in m.SUMMARY_KEYS} == untouched
    assert after["ep-2"] == before["ep-2"]
    assert outcome.result["counts"] == {"recovered": 1, "already_recovered": 0}


def test_a_dry_run_writes_nothing_and_counts_the_one_it_would_recover(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _two(engine, tmp_path / "corpus", _broken())
    before = _attrs(engine)
    outcome = run_migration(migrator, m.SummaryFromStoredTextMigration(), dry_run=True)
    assert outcome.result["counts"]["recovered"] == 1
    assert _attrs(engine) == before


def test_undo_restores_the_row_and_a_second_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _two(engine, tmp_path / "corpus", _broken())
    before = _attrs(engine)
    run_migration(migrator, m.SummaryFromStoredTextMigration())
    applied = _attrs(engine)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == 1
    assert _attrs(engine) == before
    run_migration(migrator, m.SummaryFromStoredTextMigration())
    assert _attrs(engine) == applied


def test_a_different_stored_text_is_refused_and_nothing_is_written(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _two(engine, tmp_path / "corpus", _broken(STORED.replace("Kremlin", "Kremlin's own")))
    before = _attrs(engine)
    with pytest.raises(RowsRefused, match=f"text_differs.*{m.NATURAL_ID}"):
        run_migration(migrator, m.SummaryFromStoredTextMigration())
    assert _attrs(engine) == before


def test_a_corpus_without_the_episode_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _corpus(engine, tmp_path / "corpus", [_doc("guid-other", "ep-2", _good())])
    with pytest.raises(RowsRefused, match=f"item_missing.*{m.NATURAL_ID}"):
        run_migration(migrator, m.SummaryFromStoredTextMigration())


def test_a_row_already_recovered_is_left_as_it_is(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _two(engine, tmp_path / "corpus", {"bullets": SIX})
    before = _attrs(engine)
    outcome = run_migration(migrator, m.SummaryFromStoredTextMigration())
    assert outcome.result["counts"] == {"recovered": 0, "already_recovered": 1}
    assert _attrs(engine) == before
