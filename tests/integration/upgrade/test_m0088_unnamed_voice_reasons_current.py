"""0088 on rows: each stored voice reason becomes the one Common's writer gives it; a named voice
loses ``reason`` and ``expected``; nothing else moves, and undo restores the rows."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any, Dict, Iterator, List

import pytest
from sqlalchemy import create_engine, insert, select, text
from sqlalchemy.engine import Engine

from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_revision,
    item_sidecars,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0088_unnamed_voice_reasons_current as m
from podcast_scraper.upgrade.rows import migrator_engine, run_migration, undo_migration
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

AD = "an ad voice (typed commercial): ad voices are not named"
RAW = "no self-introduction in own turns and no guests were detected for this episode"
PUBLISHED = dt.datetime(2026, 3, 1, 12, 0, tzinfo=dt.timezone.utc)

STALE: Dict[str, Any] = {
    "summary": {"show_centric": False, "named": 1},
    "voices": [
        {"voice": "SPEAKER_00", "named": True, "source": "detector", "role": "host",
         "voice_type": "person", "expected": False, "reason": RAW},
        {"voice": "SPEAKER_01", "named": False, "source": "raw", "role": "guest",
         "voice_type": "commercial", "expected": True, "reason": RAW},
        {"voice": "SPEAKER_02", "named": False, "source": "raw", "role": "guest",
         "voice_type": "commercial", "expected": True},
        {"voice": "SPEAKER_03", "named": False, "source": "talk_floor", "role": "guest",
         "voice_type": "unknown", "expected": False, "reason": RAW},
        {"voice": "SPEAKER_04", "named": False, "source": "raw", "role": "guest",
         "voice_type": "unknown", "expected": False, "reason": RAW},
    ],
}  # fmt: skip
CURRENT: Dict[str, Any] = {
    "voices": [
        {"voice": "SPEAKER_00", "named": False, "source": "raw", "role": "guest",
         "voice_type": "unknown", "expected": False, "reason": RAW},
    ],
}  # fmt: skip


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


def _item(c: Any, source: int, natural_id: str) -> int:
    statement = (
        insert(content_items)
        .values(
            natural_id=natural_id,
            slug=f"{natural_id}-slug",
            source_id=source,
            external_item_id=f"ext-{natural_id}",
            content_type="podcast_episode",
            title=f"Episode {natural_id}",
            published_at=PUBLISHED,
        )
        .returning(content_items.c.item_id)
    )
    return int(c.execute(statement).scalar_one())


@pytest.fixture
def items(engine: Engine) -> Dict[str, int]:
    with engine.begin() as c:
        source = ensure_source(
            c,
            {"feed": {"feed_id": generate_feed_id("https://a.example/feed.xml"), "title": "Show"}},
        )
        stale, current = _item(c, source, "ep88a"), _item(c, source, "ep88b")
        c.execute(
            insert(item_sidecars),
            [
                {"item_id": stale, "kind": "speaker_diagnostics", "body": STALE},
                {"item_id": current, "kind": "speaker_diagnostics", "body": CURRENT},
                {"item_id": stale, "kind": "context", "body": {"reason": RAW}},
            ],
        )
    return {"stale": stale, "current": current}


def _sidecars(engine: Engine) -> List[str]:
    with engine.connect() as c:
        rows = c.execute(text("select to_jsonb(t) from corpus.item_sidecars t")).scalars().all()
    return sorted(json.dumps(r, sort_keys=True) for r in rows)


def _body(engine: Engine, item: int, kind: str = "speaker_diagnostics") -> Dict[str, Any]:
    with engine.connect() as c:
        body = c.execute(
            select(item_sidecars.c.body).where(
                item_sidecars.c.item_id == item, item_sidecars.c.kind == kind
            )
        ).scalar_one()
    return dict(body)


def _run(migrator: Engine, **kw: Any) -> Any:
    return run_migration(migrator, m.UnnamedVoiceReasonsCurrentMigration(), options={}, **kw)


def test_apply_rewrites_adds_and_removes_and_verify_passes(
    engine: Engine, migrator: Engine, items: Dict[str, int]
) -> None:
    out = _run(migrator)
    assert out.result["verify"]["ok"] is True, out.result
    counts = out.result["counts"]
    assert (counts["reasons_rewritten"], counts["reasons_added"], counts["reasons_removed"]) == (
        2,
        1,
        1,
    )
    assert (counts["sidecars_read"], counts["sidecars_changed"]) == (2, 1)
    voices = {v["voice"]: v for v in _body(engine, items["stale"])["voices"]}
    assert "reason" not in voices["SPEAKER_00"] and "expected" not in voices["SPEAKER_00"]
    assert voices["SPEAKER_01"]["reason"] == AD and voices["SPEAKER_02"]["reason"] == AD
    assert voices["SPEAKER_03"]["reason"].startswith("named, then removed by the talk floor")
    assert voices["SPEAKER_04"] == STALE["voices"][4]
    assert voices["SPEAKER_01"]["expected"] is True
    assert [v["voice"] for v in _body(engine, items["stale"])["voices"]] == [
        v["voice"] for v in STALE["voices"]
    ]


def test_nothing_else_moves(engine: Engine, migrator: Engine, items: Dict[str, int]) -> None:
    _run(migrator)
    assert _body(engine, items["current"]) == CURRENT
    assert _body(engine, items["stale"], "context") == {"reason": RAW}
    assert _body(engine, items["stale"])["summary"] == STALE["summary"]


def test_the_changed_row_s_updated_at_moves(
    engine: Engine, migrator: Engine, items: Dict[str, int]
) -> None:
    def stamps() -> Dict[int, Any]:
        with engine.connect() as c:
            rows = c.execute(
                select(item_sidecars.c.item_id, item_sidecars.c.updated_at).where(
                    item_sidecars.c.kind == "speaker_diagnostics"
                )
            ).all()
        return dict(rows)

    before = stamps()
    _run(migrator)
    after = stamps()
    assert after[items["stale"]] != before[items["stale"]]
    assert after[items["current"]] == before[items["current"]]


def test_a_dry_run_writes_nothing(engine: Engine, migrator: Engine, items: Dict[str, int]) -> None:
    before = _sidecars(engine)
    out = _run(migrator, dry_run=True)
    assert out.result["counts"]["sidecars_changed"] == 1
    assert _sidecars(engine) == before


def test_undo_restores_the_rows_exactly(
    engine: Engine, migrator: Engine, items: Dict[str, int]
) -> None:
    before = _sidecars(engine)
    _run(migrator)
    assert _sidecars(engine) != before
    undo_migration(migrator, m.MIGRATION_ID)
    assert _sidecars(engine) == before


def test_verify_fails_on_a_body_the_rule_would_still_change(
    engine: Engine, items: Dict[str, int]
) -> None:
    with engine.connect() as c:
        ok, message = m.UnnamedVoiceReasonsCurrentMigration().verify_rows(c)
    assert ok is False and "1 sidecar(s)" in message
