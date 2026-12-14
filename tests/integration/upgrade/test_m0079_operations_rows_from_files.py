"""0079: the operations files' history becomes rows (incidents, parked state, refusals, manifests,
show events, run outcomes)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import Engine

from podcast_scraper.db import operations_rows as ops
from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.ingestion_runs import run_natural_id, run_source_natural_id
from podcast_scraper.db.schema import (
    corpus_incidents,
    corpus_metadata,
    corpus_migrations,
    corpus_revision,
    ingestion_runs,
    migration_receipts,
    parked_items,
    processing_manifests,
    run_item_outcomes,
    source_events,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0079_operations_rows_from_files as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
    VerifyFailed,
)
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

FEED = "https://shows.example/feed.xml"
UUID = "0a1b2c3d-0000-4000-8000-000000000001"
RUN_A = f"run_{UUID}_20261101-010101"  # given --run-id: its key is the uuid
RUN_B = "run_20261102-020202"  # no --run-id: its key is the directory's name
RUN_NONE = "run_20261103-030303"  # a run directory with no ingestion_runs row
NEWS_RUN = "run_20261104-040404"
TABLES = (corpus_incidents, parked_items, processing_manifests, run_item_outcomes, source_events)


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


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _lines(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _manifest(episode_id: str, run: str, updated: str, stage: str) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "episode_id": episode_id,
        "feed_id": generate_feed_id(FEED),
        "run_id": run,
        "generated_at": "2026-11-01T01:01:01+00:00",
        "stages": {stage: {"ran": True, "status": "ok"}},
        "quality_flags": [],
        "cost_usd_total": 0.25,
        "git_sha": "abc123",
        "git_dirty": False,
        "pipeline_composition_version": "pcv1",
        "updated_at": updated,
    }


def _corpus(root: Path) -> Path:
    """A small corpus of every file kind 0079 reads, beside what it must leave alone."""
    feed = root / "feeds" / "rss_shows.example_0000"
    _write(feed / "show.json", {"feed": {"url": FEED, "feed_id": generate_feed_id(FEED)}})
    _lines(
        root / "corpus_incidents.jsonl",
        [
            {
                "scope": "batch",
                "category": "policy",
                "stage": "transcription",
                "exception_type": "CostCapExceeded",
                "message": "cap",
                "feed_url": FEED,
                "occurred_at": "2026-10-01T00:00:00Z",
                "schema_version": "1.0.0",
            },
            {
                "scope": "episode",
                "category": "hard",
                "stage": "summary",
                "exception_type": "Boom",
                "message": "boom",
                "feed_url": FEED,
                "episode_id": "ep-2",
                "episode_idx": 2,
                "occurred_at": "2026-10-02T00:00:00Z",
                "schema_version": "1.0.0",
            },
        ],
    )
    _lines(
        feed / RUN_A / "corpus_incidents.jsonl",
        [
            {
                "scope": "episode",
                "category": "soft",
                "stage": "metadata",
                "exception_type": "Late",
                "message": "late",
                "feed_url": FEED,
                "episode_id": "ep-1",
                "episode_idx": "1",
                "occurred_at": "2026-11-01T01:05:00Z",
                "schema_version": "1.0.0",
            }
        ],
    )
    _write(
        root / "parked_episodes.json",
        {
            "schema_version": 1,
            "park_after_failures": 2,
            "episodes": {
                "ep-parked": {
                    "feed_url": None,
                    "parked_at": "2026-11-17T08:15:20Z",
                    "failures": [{"at": "2026-11-17T08:15:20Z", "exception_type": "ParkedByHand"}],
                },
                "ep-counting": {
                    "feed_url": FEED,
                    "parked_at": None,
                    "failures": [{"at": "2026-11-16T00:00:00Z", "stage": "diarization"}],
                },
            },
        },
    )
    refusals = root / ".language_refusals"
    matched = refusals / f"{hashlib.sha1(b'ep-refused', usedforsecurity=False).hexdigest()}.json"
    _write(matched, {"requested": "en", "detail": "not en", "title": "T", "detected": None})
    os.utime(matched, (1767225600, 1767225600))  # 2026-01-01T00:00:00Z
    _write(
        refusals / f"{hashlib.sha1(b'nobody', usedforsecurity=False).hexdigest()}.json",
        {"requested": "en"},
    )
    _write(
        feed / RUN_B / "metadata" / "0003 - Refused.metadata.json",
        {"episode": {"episode_id": "ep-refused"}},
    )
    for run, ep, stage in ((RUN_A, "ep-1", "asr"), (RUN_B, "ep-1", "summary")):
        _write(
            feed / run / "transcripts" / f"0001 - One_{run}.manifest.json",
            _manifest(ep, run, "2026-11-01T02:00:00+00:00", stage),
        )
        _write(
            feed / run / "metadata" / f"0001 - One_{run}.metadata.json",
            {"episode": {"episode_id": ep}},
        )
    # RUN_A: a newer title's manifest of ep-2 (with its metadata) and an older one left behind.
    _write(
        feed / RUN_A / "transcripts" / "0002 - New title.manifest.json",
        _manifest("ep-2", RUN_A, "2026-11-01T01:00:00+00:00", "kg"),
    )
    _write(
        feed / RUN_A / "metadata" / "0002 - New title.metadata.json",
        {"episode": {"episode_id": "ep-2"}},
    )
    _write(
        feed / RUN_A / "transcripts" / "0002 - Old title.manifest.json",
        _manifest("ep-2", RUN_A, "2026-11-09T00:00:00+00:00", "gi"),
    )
    news = root / "sources" / "news_article" / "rss_other.example_1111" / NEWS_RUN / "transcripts"
    _write(
        news / "0000 - News.manifest.json",
        _manifest("news-1", NEWS_RUN, "2026-11-04T04:05:00+00:00", "summary"),
    )
    for run, status_rows, created in (
        (
            RUN_A,
            [
                ("ep-1", "ok", None),
                ("ep-2", "failed", "boom"),
                ("ep-9", "skipped", None),
                ("ep-6", "untraced", None),
            ],
            "2026-11-01T03:00:00Z",
        ),
        (
            RUN_B,
            [("ep-1", "ok", None), ("ep-3", "failed", "first"), ("ep-4", "failed", "second")],
            "2026-11-02T03:00:00Z",
        ),
        (RUN_NONE, [("ep-5", "ok", None)], "2026-11-03T03:00:00Z"),
    ):
        _write(
            feed / run / "index.json",
            {
                "run_id": UUID if run == RUN_A else None,
                "feed_url": FEED,
                "created_at": created,
                "episodes": [
                    {
                        "episode_id": ep,
                        "status": "ok" if st == "untraced" else st,
                        "transcript_path": "transcripts/x.txt",
                        "metadata_path": "metadata/x.metadata.json",
                        "error_type": "Boom" if err else None,
                        "error_message": err,
                        # An entry the run's status map did not hold names no stage.
                        "error_stage": (
                            None if st == "untraced" else ("summary" if err else "metadata_written")
                        ),
                    }
                    for ep, st, err in status_rows
                ],
            },
        )
    events = feed / "show_events"
    _lines(
        events / f"{RUN_B}.jsonl",
        [{"ts": "2026-11-02T02:03:00+00:00", "event_type": "hosts_detected", "run_id": RUN_B}],
    )
    _lines(
        events / f"{RUN_A}.jsonl",
        [
            {"ts": "2026-11-01T01:02:00+00:00", "event_type": "hosts_detected", "run_id": UUID},
            {"ts": "2026-11-01T01:03:00+00:00", "event_type": "guests_detected", "run_id": UUID},
        ],
    )
    _lines(
        events / f"{RUN_NONE}.jsonl",
        [{"ts": "2026-11-03T03:04:00+00:00", "event_type": "hosts_detected"}],
    )
    return root


#: Each run's own summary names its failed episodes (``failure_summary``), as the run wrote it.
FAILED = {UUID: ["ep-2"], RUN_B: ["ep-3", "ep-4"]}


def _seed(engine: Engine, failed: Dict[str, List[str]] = FAILED) -> None:
    """The show's source and item rows, and runs A and B (none for RUN_NONE)."""
    doc = {
        "feed": {"feed_id": generate_feed_id(FEED), "title": "Show"},
        "episode": {"episode_id": "ep-1", "title": "One", "published_date": "2026-10-01"},
    }
    source = run_source_natural_id(FEED)
    with engine.begin() as c:
        source_id = ensure_source(c, doc)
        upsert_item(c, doc, source_id, metadata_relpath="feeds/x/run/e1.metadata.json")
        for key, at in ((UUID, "2026-11-01T01:01:01Z"), (RUN_B, "2026-11-02T02:02:02Z")):
            c.execute(
                ingestion_runs.insert().values(
                    natural_id=run_natural_id(key, source),
                    source_id=source_id,
                    status="succeeded",
                    created_at=at,
                    summary={
                        "metrics": {},
                        "failure_summary": {
                            "total_failed": len(failed[key]),
                            "failed_episode_ids": failed[key],
                        },
                    },
                )
            )


def _run(migrator: Engine, corpus: Path, **kw: Any) -> Any:
    return run_migration(
        migrator, m.OperationsRowsFromFilesMigration(), options={"corpus_dir": str(corpus)}, **kw
    )


def _count(engine: Engine, table: Any) -> int:
    with engine.connect() as c:
        return int(c.execute(select(func.count()).select_from(table)).scalar_one())


def _counts(engine: Engine) -> Dict[str, int]:
    return {t.name: _count(engine, t) for t in TABLES}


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


def _rows(engine: Engine, table: Any, *order: Any) -> List[Dict[str, Any]]:
    with engine.connect() as c:
        return [dict(r._mapping) for r in c.execute(select(table).order_by(*order))]


def _run_id(engine: Engine, key: str) -> int:
    with engine.connect() as c:
        return int(
            c.execute(
                select(ingestion_runs.c.run_id).where(
                    ingestion_runs.c.natural_id == run_natural_id(key, run_source_natural_id(FEED))
                )
            ).scalar_one()
        )


EXPECTED = {
    "corpus_incidents": 3,
    "parked_items": 2,
    "processing_manifests": 4,
    "run_item_outcomes": 6,
    "source_events": 4,
}


def test_each_file_kind_becomes_the_rows_its_live_writer_writes(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _seed(engine)
    corpus = _corpus(tmp_path)
    outcome = _run(migrator, corpus)
    assert _counts(engine) == EXPECTED
    assert outcome.receipts == sum(EXPECTED.values()) == _receipts(engine)
    assert outcome.result["verify"]["ok"] is True
    run_a, run_b = _run_id(engine, UUID), _run_id(engine, RUN_B)

    incidents = _rows(engine, corpus_incidents, corpus_incidents.c.created_at)
    assert [(i["scope"], i["episode_id"], i["episode_idx"], i["run_id"]) for i in incidents] == [
        ("batch", None, None, None),
        ("episode", "ep-2", 2, None),
        ("episode", "ep-1", 1, run_a),
    ]
    assert incidents[0]["created_at"].isoformat() == "2026-10-01T00:00:00+00:00"
    assert incidents[1]["message"] == "boom" and incidents[1]["feed_url"] == FEED

    parked = {p["park_key"]: p for p in _rows(engine, parked_items, parked_items.c.park_key)}
    assert parked["ep-parked"]["parked_at"].isoformat() == "2026-11-17T08:15:20+00:00"
    assert parked["ep-parked"]["stage"] == "transcription"
    assert parked["ep-counting"]["parked_at"] is None
    assert parked["ep-counting"]["stage"] == "diarization"
    assert parked["ep-counting"]["feed_url"] == FEED
    assert all(p["released_at"] is None for p in parked.values())

    outcomes = _rows(engine, run_item_outcomes, run_item_outcomes.c.outcome_id)
    by_run = [(o["run_id"], o["outcome"], o["detail"]["episode_id"]) for o in outcomes]
    assert sorted(by_run, key=str) == sorted(
        [
            (run_a, "ok", "ep-1"),
            (run_a, "failed", "ep-2"),
            (run_b, "ok", "ep-1"),
            (run_b, "failed", "ep-3"),
            (run_b, "failed", "ep-4"),
            (run_b, "language_refused", "ep-refused"),
        ],
        key=str,
    )
    failed = next(o for o in outcomes if o["detail"]["episode_id"] == "ep-2")
    assert failed["detail"] == {
        "episode_id": "ep-2",
        "error_type": "Boom",
        "error_message": "boom",
        "stage": "summary",
    }
    ok = next(o for o in outcomes if o["detail"]["episode_id"] == "ep-1" and o["run_id"] == run_a)
    assert ok["item_id"] is not None
    refused = next(o for o in outcomes if o["outcome"] == "language_refused")
    assert refused["detail"] == {
        "episode_id": "ep-refused",
        "requested": "en",
        "detail": "not en",
        "title": "T",
        "detected": None,
    }
    assert refused["created_at"].isoformat() == "2026-01-01T00:00:00+00:00"

    manifests = {
        (r["episode_id"], r["run_dir"]): r
        for r in _rows(engine, processing_manifests, processing_manifests.c.episode_id)
    }
    assert set(manifests) == {
        ("ep-1", RUN_A),
        ("ep-1", RUN_B),
        ("ep-2", RUN_A),
        ("news-1", NEWS_RUN),
    }
    assert set(manifests[("ep-2", RUN_A)]["stages"]) == {"kg"}
    assert manifests[("ep-1", RUN_A)]["cost_usd_total"] == 0.25
    assert manifests[("ep-1", RUN_A)]["updated_at"].isoformat() == "2026-11-01T02:00:00+00:00"

    events = _rows(engine, source_events, source_events.c.event_id)
    assert [(e["event"]["ts"][:16], e["run_id"]) for e in events] == [
        ("2026-11-01T01:02", run_a),
        ("2026-11-01T01:03", run_a),
        ("2026-11-02T02:03", run_b),
        ("2026-11-03T03:04", None),
    ]
    assert events[0]["created_at"].isoformat() == "2026-11-01T01:02:00+00:00"


def test_the_readers_answer_from_the_rows_as_from_the_files(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _seed(engine)
    corpus = _corpus(tmp_path)
    _run(migrator, corpus)
    with engine.connect() as c:
        parked_file = json.loads((corpus / "parked_episodes.json").read_text())["episodes"]
        assert ops.park_entries(conn=c) == parked_file
        assert ops.latest_refusal("ep-refused", conn=c) == {
            "episode_id": "ep-refused",
            "requested": "en",
            "detail": "not en",
            "title": "T",
            "detected": None,
        }
        assert ops.latest_refusal("nobody", conn=c) is None
        kept = (
            corpus
            / "feeds"
            / "rss_shows.example_0000"
            / RUN_A
            / "transcripts"
            / "0002 - New title.manifest.json"
        )
        doc = ops.manifest_of("ep-2", RUN_A, conn=c)
        assert doc is not None
        assert {k: v for k, v in doc.items() if k not in ("generated_at", "updated_at")} == {
            k: v
            for k, v in json.loads(kept.read_text()).items()
            if k not in ("generated_at", "updated_at")
        }
        source = run_source_natural_id(FEED)
        assert source is not None
        assert [
            (name, [e["event_type"] for e in evs])
            for name, evs in ops.recent_source_events(source, 5, conn=c)
        ] == [
            (None, ["hosts_detected"]),
            (RUN_B, ["hosts_detected"]),
            (UUID, ["hosts_detected", "guests_detected"]),
        ]
        status = {s["natural_id"]: s for s in ops.source_run_status(conn=c)}
        assert (
            status[source]["run"],
            status[source]["failed_episodes"],
            status[source]["sample_error"],
        ) == (
            RUN_B,
            2,
            "first",
        )


def _live(engine: Engine, cutoff: str) -> Dict[str, Any]:
    """One live row per table, as item 38's writers would have written them after a deploy at
    ``cutoff``: a colliding park key, manifest key and outcome key, and an incident and an event
    at ``cutoff``. Returns each table's live rows as read back."""
    run_b = _run_id(engine, RUN_B)
    with engine.begin() as c:
        source_id = c.execute(select(sources.c.source_id)).scalar_one()
        c.execute(
            corpus_incidents.insert().values(
                scope="batch", category="policy", message="live", created_at=cutoff
            )
        )
        c.execute(
            parked_items.insert().values(
                park_key="ep-parked", feed_url=FEED, stage="asr", failures=[], parked_at=cutoff
            )
        )
        c.execute(
            processing_manifests.insert().values(
                episode_id="ep-1",
                run_dir=RUN_A,
                schema_version=1,
                stages={"live": {"ran": True}},
                generated_at=cutoff,
                updated_at=cutoff,
            )
        )
        c.execute(
            run_item_outcomes.insert().values(
                run_id=run_b,
                outcome="failed",
                detail={"episode_id": "ep-3", "error_message": "live"},
                created_at=cutoff,
            )
        )
        c.execute(
            source_events.insert().values(
                source_id=source_id,
                run_id=run_b,
                event={"event_type": "live", "ts": cutoff},
                created_at=cutoff,
            )
        )
    return {t.name: _rows(engine, t) for t in TABLES}


def test_live_rows_are_kept_and_history_is_added_around_them(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """Database's ruling: a pipeline job before 0079 does not block it. Live rows stay as they
    are; history is added by natural key, and before the oldest live incident and event."""
    _seed(engine)
    corpus = _corpus(tmp_path)
    live = _live(engine, "2026-11-02T00:00:00+00:00")
    outcome = _run(migrator, corpus)
    assert outcome.result["verify"]["ok"] is True
    for table in TABLES:
        after = _rows(engine, table)
        assert all(row in after for row in live[table.name]), table.name
    counts = outcome.result["counts"]
    # Incidents: the two root lines (October) are older than the cutoff; the run-level line
    # (2026-11-01T01:05) is older too. Events: the two of 2026-11-01 are; 11-02T02:03 and 11-03
    # are at or after it.
    assert (
        counts["corpus_incidents"] == 3 and counts["not_written_incident_at_or_after_cutoff"] == 0
    )
    assert counts["source_events"] == 2 and counts["not_written_event_at_or_after_cutoff"] == 2
    assert counts["parked_items"] == 1 and counts["not_written_parked_live_row"] == 1
    assert counts["processing_manifests"] == 3 and counts["not_written_manifest_live_row"] == 1
    assert counts["run_item_outcomes"] == 5 and counts["not_written_outcome_live_row"] == 1
    assert _counts(engine) == {
        k: v + 1
        for k, v in {
            "corpus_incidents": 3,
            "parked_items": 1,
            "processing_manifests": 3,
            "run_item_outcomes": 5,
            "source_events": 2,
        }.items()
    }
    with engine.connect() as c:
        ranked = ops.recent_source_events(run_source_natural_id(FEED) or "", 5, conn=c)
    assert [(name, [e["event_type"] for e in evs]) for name, evs in ranked] == [
        (RUN_B, ["live"]),
        (UUID, ["hosts_detected", "guests_detected"]),
    ]
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == outcome.receipts
    assert {t.name: _rows(engine, t) for t in TABLES} == live


def test_the_cutoff_splits_incidents_on_each_side(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _seed(engine)
    corpus = _corpus(tmp_path)
    with engine.begin() as c:
        c.execute(
            corpus_incidents.insert().values(
                scope="batch", category="policy", created_at="2026-10-01T12:00:00+00:00"
            )
        )
    outcome = _run(migrator, corpus)
    counts = outcome.result["counts"]
    assert counts["corpus_incidents"] == 1
    assert counts["not_written_incident_at_or_after_cutoff"] == 2
    assert [
        r["message"] for r in _rows(engine, corpus_incidents, corpus_incidents.c.created_at)
    ] == [
        "cap",
        None,
    ]


def test_without_a_corpus_dir_the_run_is_refused(engine: Engine, migrator: Engine) -> None:
    _seed(engine)
    with pytest.raises(RowsRefused, match="corpus_dir"):
        run_migration(migrator, m.OperationsRowsFromFilesMigration(), options={})
    assert _counts(engine) == dict.fromkeys(EXPECTED, 0)


def test_a_corpus_dir_without_feeds_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _seed(engine)
    with pytest.raises(RowsRefused, match="no feeds/"):
        _run(migrator, tmp_path)
    assert _counts(engine) == dict.fromkeys(EXPECTED, 0)


def test_the_dry_run_writes_nothing_and_counts_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _seed(engine)
    corpus = _corpus(tmp_path)
    outcome = _run(migrator, corpus, dry_run=True)
    assert outcome.result["counts"] == {**EXPECTED, **outcome.result["counts"]}
    assert {k: outcome.result["counts"][k] for k in EXPECTED} == EXPECTED
    assert _counts(engine) == dict.fromkeys(EXPECTED, 0)


def test_undo_empties_the_tables_and_apply_again_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    _seed(engine)
    corpus = _corpus(tmp_path)
    _run(migrator, corpus)

    def shape() -> List[Any]:
        return [
            sorted(
                json.dumps(
                    {k: v for k, v in r.items() if not k.endswith("_id") or k == "episode_id"},
                    default=str,
                    sort_keys=True,
                )
                for r in _rows(engine, t)
            )
            for t in TABLES
        ]

    applied = shape()
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, corpus)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == sum(EXPECTED.values())
    assert _counts(engine) == dict.fromkeys(EXPECTED, 0)
    _run(migrator, corpus)
    assert shape() == applied


def test_the_files_are_left_as_they_were(engine: Engine, migrator: Engine, tmp_path: Path) -> None:
    _seed(engine)
    corpus = _corpus(tmp_path)
    before = {p: (p.read_bytes(), p.stat().st_mtime) for p in corpus.rglob("*") if p.is_file()}
    _run(migrator, corpus)
    assert {
        p: (p.read_bytes(), p.stat().st_mtime) for p in corpus.rglob("*") if p.is_file()
    } == before


def test_a_run_whose_summary_names_other_failures_fails_the_verify_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """The failed rows come from the index; the run's own summary is the second source."""
    _seed(engine, failed={UUID: ["ep-2"], RUN_B: ["ep-3"]})
    corpus = _corpus(tmp_path)
    with pytest.raises(VerifyFailed, match="failed"):
        _run(migrator, corpus)
    assert _counts(engine) == dict.fromkeys(EXPECTED, 0) and _receipts(engine) == 0


def test_a_newer_live_refusal_in_another_run_stays_the_latest(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """The refusal file (2026-01-01) is added beside a live refusal of the same episode in another
    run (2026-11-05): the live one stays the latest the skip gate reads, and the verify expects
    that (the fable advisor's review, 2026-12-14)."""
    _seed(engine)
    corpus = _corpus(tmp_path)
    live = {"episode_id": "ep-refused", "requested": "en", "detail": "live"}
    with engine.begin() as c:
        c.execute(
            run_item_outcomes.insert().values(
                run_id=_run_id(engine, UUID),
                outcome="language_refused",
                detail=live,
                created_at="2026-11-05T00:00:00+00:00",
            )
        )
    outcome = _run(migrator, corpus)
    assert outcome.result["verify"]["ok"] is True, outcome.result["verify"]
    assert outcome.result["counts"]["run_item_outcomes"] == 6
    with engine.connect() as c:
        assert ops.latest_refusal("ep-refused", conn=c) == live


def test_an_undated_incident_or_event_after_the_cutoff_is_counted_as_undated(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """A record with no time of its own is dated by its file's mtime; a file written since the
    cutoff put it among the post-cutover records, so the dry run did not show the history it
    dropped. It is counted as undated (the fable advisor's review, 2026-12-14)."""
    _seed(engine)
    corpus = _corpus(tmp_path)
    feed = next((corpus / "feeds").iterdir())
    with (corpus / "corpus_incidents.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"scope": "batch", "category": "policy", "message": "no time"}) + "\n")
    with (feed / "show_events" / f"{RUN_A}.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event_type": "hosts_detected", "run_id": UUID}) + "\n")
    _live(engine, "2026-11-02T00:00:00+00:00")
    counts = _run(migrator, corpus).result["counts"]
    assert counts["not_written_incident_undated"] == 1
    assert counts["not_written_incident_at_or_after_cutoff"] == 0
    assert counts["not_written_event_undated"] == 1
    assert counts["not_written_event_at_or_after_cutoff"] == 2
