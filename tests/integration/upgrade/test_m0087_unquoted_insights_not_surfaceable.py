"""0087: every served insight with no supporting quote is stored not surfaceable, routed by its tier."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest
from sqlalchemy import create_engine, insert, select, text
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
    segments,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0087_unquoted_insights_not_surfaceable as m
from podcast_scraper.upgrade.migrations.m0072_published_names_completed import route_and_tag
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

PUBLISHED = dt.datetime(2026, 3, 1, 12, 0, tzinfo=dt.timezone.utc)
# (voice, label, voice_type, text) per segment.
SEGS: List[Tuple[str, str, Optional[str], str]] = [
    ("SPEAKER_00", "Ana Lee", None, "Ana Lee: We measured the soil twice."),
    ("SPEAKER_01", "SPEAKER_01", None, " SPEAKER_01: Nobody named this voice."),
    ("SPEAKER_02", "SPEAKER_02", "commercial", " SPEAKER_02: Buy the product today."),
]
# (name, first quote's segment or None, stored type, stored surfaceable, stored routing, tier)
INSIGHTS: List[Tuple[str, Optional[int], Optional[str], Optional[bool], str, int]] = [
    ("t3", None, None, None, "surface", 3),  # unquoted, shown by the old writer: connect
    ("t2", None, None, None, "surface", 2),  # unquoted, shown by the old writer: connect
    ("t0", None, None, None, "drop", 0),  # unquoted filler: stays drop, not surfaceable
    ("right", None, "commercial", False, "connect", 3),  # unquoted, already the writer's
    ("quoted", 0, None, None, "surface", 3),  # quoted: never touched
]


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
def world(engine: Engine) -> Dict[str, int]:
    """One served episode, its adfree transcript and the four insights of :data:`INSIGHTS`."""
    texts = [t for *_x, t in SEGS]
    ids: Dict[str, int] = {}
    with engine.begin() as c:
        source = ensure_source(
            c, {"feed": {"feed_id": generate_feed_id("https://b.example/f.xml"), "title": "Show"}}
        )
        item = c.execute(
            insert(content_items)
            .values(
                natural_id="ep87",
                slug="ep87-slug",
                source_id=source,
                external_item_id="ext-87",
                content_type="podcast_episode",
                title="Episode 87",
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
        c.execute(
            insert(segments),
            [
                {
                    "item_id": item,
                    "document_id": doc,
                    "seq": seq,
                    "text": t,
                    "speaker_label": label,
                    "voice_type": vtype,
                    "voice_id": voice,
                }
                for seq, (voice, label, vtype, t) in enumerate(SEGS)
            ],
        )
        for n, (name, seg, vtype, surf, routing, tier) in enumerate(INSIGHTS):
            ins = c.execute(
                insert(insights)
                .values(
                    natural_id=f"ep87:{name}",
                    item_id=item,
                    document_id=doc,
                    insight_type="claim",
                    rank=n,
                    # As stamped for the stored flags, so only a flag change moves it.
                    salience=route_and_tag(tier, seg is not None, surf)[1],
                    routing_tag=routing,
                    surfaceable=surf,
                    grounded=seg is not None,
                    tier=tier,
                    text_origin="authored",
                    text=f"insight {name}",
                    speaker_voice_type=vtype,
                )
                .returning(insights.c.insight_id)
            ).scalar_one()
            ids[name] = ins
            if seg is None:
                continue
            start = sum(len(t) for t in texts[:seg])
            ev = c.execute(
                insert(evidence)
                .values(
                    natural_id=f"ep87:q:{name}",
                    item_id=item,
                    document_id=doc,
                    start_seq=seg,
                    start_offset=0,
                    end_seq=seg,
                    end_offset=5,
                    char_start=start,
                    char_end=start + 5,
                    text=texts[seg][:5],
                )
                .returning(evidence.c.evidence_id)
            ).scalar_one()
            c.execute(insert(insight_support).values(insight_id=ins, evidence_id=ev, ord=0))
    return ids


def _flags(engine: Engine) -> Dict[int, Tuple[Any, ...]]:
    with engine.connect() as c:
        rows = c.execute(
            select(
                insights.c.insight_id,
                insights.c.surfaceable,
                insights.c.routing_tag,
                insights.c.salience,
                insights.c.speaker_voice_type,
                insights.c.rank,
                insights.c.visible,
            )
        ).all()
    return {r[0]: tuple(r[1:]) for r in rows}


#: Each table the tests compare, as its own literal statement.
_TABLE_ROWS = {
    "insights": "SELECT to_jsonb(t) FROM corpus.insights t",
    "insight_support": "SELECT to_jsonb(t) FROM corpus.insight_support t",
}


def _table_json(engine: Engine, table: str) -> List[str]:
    with engine.connect() as c:
        rows = c.execute(text(_TABLE_ROWS[table])).scalars().all()
    return sorted(json.dumps(r, sort_keys=True) for r in rows)


def test_each_unquoted_insight_takes_the_writers_flags(
    engine: Engine, migrator: Engine, world: Dict[str, int]
) -> None:
    before = _flags(engine)
    support = _table_json(engine, "insight_support")
    out = run_migration(migrator, m.UnquotedInsightsNotSurfaceableMigration(), options={})
    assert out.result["verify"]["ok"], out.result["verify"]
    counts = out.result["counts"]
    assert counts == {
        "insights_read": 4,
        "insights_changed": 3,
        "routing_changed": 2,
        "surfaceable_changed": 3,
    }
    after = _flags(engine)
    assert after[world["t3"]][:3] == (False, "connect", pytest.approx(0.7))
    assert after[world["t2"]][:3] == (False, "connect", pytest.approx(0.4667))
    assert after[world["t0"]][:3] == (False, "drop", pytest.approx(0.0))
    assert after[world["right"]] == before[world["right"]]
    assert after[world["quoted"]] == before[world["quoted"]]
    for name in INSIGHTS_NAMES:
        # voice type, rank and visible never move
        assert after[world[name]][3:] == before[world[name]][3:], name
    assert _table_json(engine, "insight_support") == support


INSIGHTS_NAMES = [name for name, *_x in INSIGHTS]


def test_after_the_apply_the_rule_holds_and_a_second_apply_is_refused(
    engine: Engine, migrator: Engine, world: Dict[str, int]
) -> None:
    run_migration(migrator, m.UnquotedInsightsNotSurfaceableMigration(), options={})
    after = _table_json(engine, "insights")
    with engine.connect() as c:
        assert m.UnquotedInsightsNotSurfaceableMigration().verify_rows(c)[0]
    with pytest.raises(RowsRefused, match="applied already"):
        run_migration(migrator, m.UnquotedInsightsNotSurfaceableMigration(), options={})
    assert _table_json(engine, "insights") == after


def test_verify_fails_and_names_the_unquoted_insights_that_differ(
    engine: Engine, world: Dict[str, int]
) -> None:
    with engine.connect() as c:
        ok, message = m.UnquotedInsightsNotSurfaceableMigration().verify_rows(c)
    assert ok is False
    assert message.startswith("3 unquoted insight(s) differ from the rule")
    for name in ("t3", "t2", "t0"):
        assert str(world[name]) in message
    named = message.split("e.g.")[1]
    assert str(world["right"]) not in named and str(world["quoted"]) not in named


def test_a_dry_run_writes_nothing_and_undo_restores_every_insight(
    engine: Engine, migrator: Engine, world: Dict[str, int]
) -> None:
    before = _table_json(engine, "insights")
    dry = run_migration(
        migrator, m.UnquotedInsightsNotSurfaceableMigration(), options={}, dry_run=True
    )
    assert dry.result["counts"]["insights_changed"] == 3
    assert _table_json(engine, "insights") == before
    run_migration(migrator, m.UnquotedInsightsNotSurfaceableMigration(), options={})
    assert _table_json(engine, "insights") != before
    undo_migration(migrator, m.MIGRATION_ID)
    assert _table_json(engine, "insights") == before
