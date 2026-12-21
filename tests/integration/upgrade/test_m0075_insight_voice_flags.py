"""0075: every served insight's voice flags are what the GI writer stamps from its first quote."""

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
from podcast_scraper.upgrade.migrations import m0075_insight_voice_flags as m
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
    ("hidden", 1, None, None, "surface", 3),  # an unnamed voice: unknown, hidden
    ("shown", 0, "commercial", False, "connect", 2),  # a named voice once typed commercial
    ("no-quote", None, "commercial", False, "connect", 2),  # ungrounded: left as stored (C1)
    ("right", 2, "commercial", False, "connect", 3),  # already the writer's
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
                natural_id="ep75",
                slug="ep75-slug",
                source_id=source,
                external_item_id="ext-75",
                content_type="podcast_episode",
                title="Episode 75",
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
                    natural_id=f"ep75:{name}",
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
                    natural_id=f"ep75:q:{name}",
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
                insights.c.speaker_voice_type,
                insights.c.surfaceable,
                insights.c.routing_tag,
                insights.c.salience,
            )
        ).all()
    return {r[0]: tuple(r[1:]) for r in rows}


def _insights_json(engine: Engine) -> List[str]:
    with engine.connect() as c:
        rows = c.execute(text("SELECT to_jsonb(t) FROM corpus.insights t")).scalars().all()
    return sorted(json.dumps(r, sort_keys=True) for r in rows)


def test_each_insight_takes_the_writers_flags(
    engine: Engine, migrator: Engine, world: Dict[str, int]
) -> None:
    out = run_migration(migrator, m.InsightVoiceFlagsMigration(), options={})
    assert out.result["verify"]["ok"], out.result["verify"]
    counts = out.result["counts"]
    assert counts["insights_read"] == 4 and counts["insights_changed"] == 2
    assert counts["type_changed"] == 2 and counts["surfaceable_changed"] == 2
    flags = _flags(engine)
    assert flags[world["hidden"]][:3] == ("unknown", False, "connect")
    assert flags[world["shown"]][:3] == (None, None, "surface")
    assert flags[world["no-quote"]][:3] == ("commercial", False, "connect")
    assert flags[world["right"]][:3] == ("commercial", False, "connect")


def test_after_the_apply_the_rule_holds_and_a_second_apply_is_refused(
    engine: Engine, migrator: Engine, world: Dict[str, int]
) -> None:
    run_migration(migrator, m.InsightVoiceFlagsMigration(), options={})
    after = _insights_json(engine)
    with engine.connect() as c:
        assert m.InsightVoiceFlagsMigration().verify_rows(c)[0]
    with pytest.raises(RowsRefused, match="applied already"):
        run_migration(migrator, m.InsightVoiceFlagsMigration(), options={})
    assert _insights_json(engine) == after


def test_verify_fails_and_names_the_insights_whose_flags_differ(
    engine: Engine, world: Dict[str, int]
) -> None:
    """Before the apply, the two insights the rule changes are the ones verify reports (step 8
    reviewer, 2026-12-19: no test drove verify to False)."""
    with engine.connect() as c:
        ok, message = m.InsightVoiceFlagsMigration().verify_rows(c)
    assert ok is False
    assert message.startswith("2 insight(s) differ from the rule")
    assert str(world["hidden"]) in message and str(world["shown"]) in message
    assert str(world["right"]) not in message.split("e.g.")[1]


def test_a_dry_run_writes_nothing_and_undo_restores_every_insight(
    engine: Engine, migrator: Engine, world: Dict[str, int]
) -> None:
    before = _insights_json(engine)
    dry = run_migration(migrator, m.InsightVoiceFlagsMigration(), options={}, dry_run=True)
    assert dry.result["counts"]["insights_changed"] == 2
    assert _insights_json(engine) == before
    run_migration(migrator, m.InsightVoiceFlagsMigration(), options={})
    assert _insights_json(engine) != before
    undo_migration(migrator, m.MIGRATION_ID)
    assert _insights_json(engine) == before
