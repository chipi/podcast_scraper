"""The row writers of five corpus tables (``db/operations_rows.py``), and the file writers that call
them: ``corpus_incidents``, ``run_item_outcomes``, ``processing_stages``, ``parked_items`` and
``source_events``. The files are written as before; the rows are written beside them."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine

from podcast_scraper import config
from podcast_scraper.db import engines, ingestion_runs, operations_rows as rows
from podcast_scraper.db.corpus_writer import ENV_STRICT
from podcast_scraper.db.schema import (
    corpus_incidents,
    ingestion_runs as runs_table,
    parked_items,
    processing_stages,
    run_item_outcomes,
    source_events,
)
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, normalize_url
from podcast_scraper.models import Episode
from podcast_scraper.utils.corpus_incidents import append_corpus_incident
from podcast_scraper.workflow import (
    episode_park,
    episode_processor,
    orchestration,
    processing_manifest,
    show_events,
)
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.app]

FEED = "https://example.com/feed.xml"


@pytest.fixture
def db(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:  # noqa: F811
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    monkeypatch.delenv(ENV_STRICT, raising=False)
    engines.reset_engines()
    rows.OUTCOMES.clear()
    ingestion_runs.OUTCOMES.clear()
    engine = create_engine(normalize_url(url))
    yield engine
    engine.dispose()
    engines.reset_engines()
    _empty_corpus(url)


def _all(engine: Engine, table: Any) -> list[Any]:
    with engine.connect() as conn:
        return list(conn.execute(select(table).order_by(list(table.primary_key.columns)[0])))


def _open_run(engine: Engine, key: str = "job-1", feed: Optional[str] = FEED) -> int:
    ingestion_runs.record_run(key, feed, status=ingestion_runs.RUNNING)
    natural = ingestion_runs.run_natural_id(key, ingestion_runs.run_source_natural_id(feed))
    with engine.connect() as conn:
        return int(
            conn.execute(
                select(runs_table.c.run_id).where(runs_table.c.natural_id == natural)
            ).scalar_one()
        )


def _a_source_and_item(engine: Engine, episode_id: str = "ep-1") -> tuple[int, int]:
    with engine.begin() as conn:
        source_id = _source(conn, ingestion_runs.run_source_natural_id(FEED) or "podcast:x")
        item_id = _item(conn, source_id, "1", natural_id=episode_id)
    return source_id, item_id


def _incident(**over: Any) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "occurred_at": "2026-12-11T10:00:00Z",
        "scope": "episode",
        "category": "hard",
        "exception_type": "ValueError",
        "message": "it broke",
        "stage": "transcription",
        "feed_url": FEED,
        "episode_id": "ep-1",
        "episode_idx": 3,
        **over,
    }


# One call per writer, for the tests every writer shares: nothing configured, a broken engine.
WRITERS: dict[str, Callable[[], str]] = {
    "corpus_incidents": lambda: rows.record_incident(_incident(), run_key="job-1"),
    "run_item_outcomes": lambda: rows.record_run_outcomes(
        "job-1", FEED, {"ep-1": {"status": "ok"}}
    ),
    "processing_stages": lambda: rows.record_stage(
        "ep-1", "asr", {"ran": True}, run_key="job-1", rss_url=FEED
    ),
    "parked_items": lambda: rows.record_parked(
        "ep-1", feed_url=FEED, stage="transcription", failures=[], parked_at="2026-12-11T10:00:00Z"
    ),
    "source_events": lambda: rows.record_source_event(
        {"event_type": "hosts_detected"}, run_key="job-1", rss_url=FEED
    ),
}


@pytest.mark.parametrize("table", list(WRITERS))
def test_with_no_pipeline_url_nothing_is_written_and_it_is_counted(
    table: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    rows.OUTCOMES.clear()
    assert WRITERS[table]() == "not_configured"
    assert rows.OUTCOMES[table]["not_configured"] == 1


@pytest.mark.parametrize("table", list(WRITERS))
@pytest.mark.parametrize("strict", ["", "1"])
def test_a_failing_write_is_counted_logged_and_never_raises_even_when_strict(
    table: str,
    strict: str,
    db: Engine,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken() -> Engine:
        raise RuntimeError("the database is gone")

    monkeypatch.setattr(engines, "pipeline_rw_engine", broken)
    monkeypatch.setenv(ENV_STRICT, strict)
    rows.OUTCOMES.clear()
    with caplog.at_level("ERROR", logger=rows.__name__):
        assert WRITERS[table]() == "failed"
    assert rows.OUTCOMES[table]["failed"] == 1
    errors = [r for r in caplog.records if r.levelname == "ERROR" and r.name == rows.__name__]
    assert len(errors) == 1
    assert table in errors[0].getMessage() and "the database is gone" in errors[0].getMessage()


def test_a_constraint_violation_is_a_counted_failure_even_when_strict(
    db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rows.record_incident(_incident(category=None)) == "failed"
    monkeypatch.setenv(ENV_STRICT, "1")
    assert rows.record_incident(_incident(category=None)) == "failed"
    assert _all(db, corpus_incidents) == []


def test_strict_and_a_failing_row_still_write_the_incident_file_and_return(
    db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> Engine:
        raise RuntimeError("the database is gone")

    monkeypatch.setattr(engines, "pipeline_rw_engine", broken)
    monkeypatch.setenv(ENV_STRICT, "1")
    log = tmp_path / "corpus_incidents.jsonl"
    append_corpus_incident(
        str(log),
        scope="episode",
        category="policy",
        message="a failure being recorded",
        exception_type="RuntimeError",
        run_key="job-1",
    )
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and "a failure being recorded" in lines[0]


# 1. corpus_incidents


def test_an_incident_row_carries_the_jsonl_line_and_the_runs_id(db: Engine) -> None:
    run_id = _open_run(db)
    assert rows.record_incident(_incident(), run_key="job-1") == "written"
    [row] = _all(db, corpus_incidents)
    assert (row.run_id, row.scope, row.category, row.stage) == (
        run_id,
        "episode",
        "hard",
        "transcription",
    )
    assert (row.exception_type, row.message, row.feed_url, row.episode_id) == (
        "ValueError",
        "it broke",
        FEED,
        "ep-1",
    )


def test_an_incident_of_an_unknown_or_absent_run_has_no_run_id_and_is_still_written(
    db: Engine,
) -> None:
    rows.record_incident(_incident(), run_key="nobody")
    rows.record_incident(_incident())
    assert [r.run_id for r in _all(db, corpus_incidents)] == [None, None]


def test_the_run_is_found_by_its_key_alone_when_one_feed_ran_it(db: Engine) -> None:
    run_id = _open_run(db)
    rows.record_incident(_incident(feed_url=None), run_key="job-1")
    assert _all(db, corpus_incidents)[0].run_id == run_id


def test_a_run_key_two_feeds_share_is_not_guessed_without_the_feed(db: Engine) -> None:
    _open_run(db)
    other = _open_run(db, feed="https://example.org/other.xml")
    rows.record_incident(_incident(feed_url="https://example.org/other.xml"), run_key="job-1")
    rows.record_incident(_incident(feed_url=None), run_key="job-1")
    assert [r.run_id for r in _all(db, corpus_incidents)] == [other, None]


def test_the_incident_file_is_written_as_before_and_the_row_beside_it(
    db: Engine, tmp_path: Path
) -> None:
    run_id = _open_run(db)
    log = tmp_path / "corpus_incidents.jsonl"
    append_corpus_incident(
        str(log),
        scope="episode",
        category="soft",
        message="slow",
        exception_type="Timeout",
        stage="rss",
        feed_url=FEED,
        episode_id="ep-1",
        episode_idx=2,
        run_key="job-1",
    )
    [line] = log.read_text(encoding="utf-8").splitlines()
    assert set(json.loads(line)) == {
        "schema_version",
        "occurred_at",
        "scope",
        "category",
        "exception_type",
        "message",
        "stage",
        "feed_url",
        "episode_id",
        "episode_idx",
    }
    [row] = _all(db, corpus_incidents)
    assert (row.run_id, row.category, row.message, row.episode_id) == (
        run_id,
        "soft",
        "slow",
        "ep-1",
    )


def test_the_incident_file_is_written_with_no_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    log = tmp_path / "c.jsonl"
    append_corpus_incident(
        str(log), scope="batch", category="policy", message="m", exception_type="X"
    )
    assert len(log.read_text(encoding="utf-8").splitlines()) == 1


def test_an_incident_with_no_log_path_writes_no_row(db: Engine) -> None:
    append_corpus_incident(
        None, scope="batch", category="policy", message="m", exception_type="X", run_key="job-1"
    )
    assert _all(db, corpus_incidents) == []


def test_a_real_caller_passes_the_run_key_to_the_incident(db: Engine, tmp_path: Path) -> None:
    run_id = _open_run(db)
    cfg = config.Config(
        rss=FEED,
        output_dir=str(tmp_path),
        run_id="job-1",
        incident_log_path=str(tmp_path / "corpus_incidents.jsonl"),
    )
    job = SimpleNamespace(episode=None, idx=0)
    episode_processor._append_preprocessing_incident(cfg, job, message="ffmpeg failed")  # type: ignore[arg-type]
    [row] = _all(db, corpus_incidents)
    assert (row.run_id, row.stage, row.message) == (run_id, "preprocessing", "ffmpeg failed")


# 2. run_item_outcomes


def test_a_run_has_one_outcome_row_per_episode_of_its_status_map(db: Engine) -> None:
    run_id = _open_run(db)
    _, item_id = _a_source_and_item(db)
    statuses: dict[str, dict[str, Any]] = {
        "ep-1": {"status": "ok", "error_type": None, "error_message": None, "stage": None},
        "ep-2": {
            "status": "failed",
            "error_type": "ValueError",
            "error_message": "bad",
            "stage": "summarize",
        },
    }
    assert rows.record_run_outcomes("job-1", FEED, statuses) == "written"
    ok, failed = _all(db, run_item_outcomes)
    assert (ok.run_id, ok.item_id, ok.outcome) == (run_id, item_id, "ok")
    assert (failed.run_id, failed.item_id, failed.outcome) == (run_id, None, "failed")
    assert failed.detail == {
        "episode_id": "ep-2",
        "error_type": "ValueError",
        "error_message": "bad",
        "stage": "summarize",
    }


def test_an_outcome_of_a_run_with_no_row_is_not_written(db: Engine) -> None:
    assert rows.record_run_outcomes("nobody", FEED, {"ep-1": {"status": "ok"}}) == "no_run"
    assert _all(db, run_item_outcomes) == []
    assert rows.OUTCOMES["run_item_outcomes"]["no_run"] == 1


def test_a_language_refusal_is_a_row_with_its_episode_in_the_detail(db: Engine) -> None:
    run_id = _open_run(db)
    assert (
        rows.record_run_item_outcome(
            "job-1", FEED, "ep-9", "language_refused", {"detail": "reads as English"}
        )
        == "written"
    )
    [row] = _all(db, run_item_outcomes)
    assert (row.run_id, row.outcome) == (run_id, "language_refused")
    assert row.detail == {"episode_id": "ep-9", "detail": "reads as English"}


def test_the_pipeline_run_end_writes_the_outcomes_beside_run_json(
    db: Engine, tmp_path: Path
) -> None:
    run_id = _open_run(db)
    metrics = MagicMock(spec=["finish", "episode_statuses"])
    metrics.finish.return_value = {"errors_total": 0}
    metrics.episode_statuses = [
        SimpleNamespace(
            episode_id="ep-1", status="ok", error_type=None, error_message=None, stage=None
        ),
        SimpleNamespace(
            episode_id="ep-2", status="skipped", error_type=None, error_message=None, stage=None
        ),
    ]
    cfg = config.Config(rss=FEED, output_dir=str(tmp_path), run_id="job-1")
    path = orchestration._finalize_run_summary(cfg, None, metrics, str(tmp_path))
    assert path is not None and Path(path).exists()
    assert [(r.run_id, r.outcome) for r in _all(db, run_item_outcomes)] == [
        (run_id, "ok"),
        (run_id, "skipped"),
    ]


def test_a_language_refusal_writes_its_row_and_its_record_file(db: Engine, tmp_path: Path) -> None:
    run_id = _open_run(db)
    item = ET.Element("item")
    ET.SubElement(item, "guid").text = "guid-1"
    episode = Episode(
        idx=1,
        title="Un episodio",
        title_safe="Un_episodio",
        item=item,
        transcript_urls=[],
        media_url="https://cdn.example/ep.mp3",
        media_type="audio/mpeg",
    )
    cfg = config.Config(rss=FEED, output_dir=str(tmp_path), run_id="job-1")
    episode_processor._record_language_refusal(episode, cfg, "reads as English", detected="en")
    assert list((tmp_path / ".language_refusals").glob("*.json"))
    [row] = _all(db, run_item_outcomes)
    assert (row.run_id, row.outcome) == (run_id, "language_refused")
    assert row.detail["detail"] == "reads as English"
    assert row.detail["episode_id"]


# 3. processing_stages


def test_a_stage_is_one_row_that_a_second_call_updates(db: Engine) -> None:
    run_id = _open_run(db)
    _, item_id = _a_source_and_item(db)
    block = {"ran": True, "method_version": "asr-gate-1", "model": "whisper", "cost_usd": 0.0}
    assert (
        rows.record_stage("ep-1", "asr", block, run_key="job-1", rss_url=FEED, git_sha="abc1234")
        == "written"
    )
    [row] = _all(db, processing_stages)
    assert (row.stage, row.run_id, row.item_id, row.status) == ("asr", run_id, item_id, "ok")
    assert (row.method_version, row.model, row.git_sha) == ("asr-gate-1", "whisper", "abc1234")
    assert row.detail == {**block, "episode_id": "ep-1"}
    rows.record_stage("ep-1", "asr", {"ran": False}, run_key="job-1", rss_url=FEED)
    rows.record_stage("ep-1", "kg", {"ran": True}, run_key="job-1", rss_url=FEED)
    asr, kg = _all(db, processing_stages)
    assert (asr.status, asr.detail) == ("skipped", {"ran": False, "episode_id": "ep-1"})
    assert kg.stage == "kg"


def test_a_failed_stage_block_is_a_failed_row(db: Engine) -> None:
    rows.record_stage(
        "ep-1",
        "kg",
        {"ran": True, "status": "failed", "error_class": "X"},
        run_key=None,
        rss_url=None,
    )
    [row] = _all(db, processing_stages)
    assert (row.status, row.run_id, row.item_id) == ("failed", None, None)


def test_a_stage_before_its_item_has_a_row_is_keyed_by_its_episode(db: Engine) -> None:
    rows.record_stage("ep-1", "asr", {"ran": True}, run_key=None, rss_url=None)
    rows.record_stage("ep-1", "asr", {"ran": False}, run_key=None, rss_url=None)
    rows.record_stage("ep-2", "asr", {"ran": True}, run_key=None, rss_url=None)
    assert len(_all(db, processing_stages)) == 2


def test_a_stage_with_no_episode_writes_no_row(db: Engine) -> None:
    assert rows.record_stage(None, "asr", {"ran": True}, run_key=None, rss_url=None) == "no_episode"
    assert _all(db, processing_stages) == []


def test_update_stage_writes_the_manifest_and_the_row_with_the_run_key(
    db: Engine, tmp_path: Path
) -> None:
    run_id = _open_run(db)
    (tmp_path / "transcripts").mkdir()
    path = processing_manifest.update_stage(
        str(tmp_path),
        "transcripts/ep.txt",
        "asr",
        processing_manifest.stage_block(ran=True, method_version="asr-gate-1"),
        episode_id="ep-1",
        feed_id=FEED,
        run_id="job-1",
        run_key="job-1",
    )
    assert path is not None
    assert json.loads(Path(path).read_text(encoding="utf-8"))["stages"]["asr"]["ran"] is True
    [row] = _all(db, processing_stages)
    assert (row.stage, row.run_id, row.method_version) == ("asr", run_id, "asr-gate-1")
    assert row.git_sha == json.loads(Path(path).read_text(encoding="utf-8"))["git_sha"]


def test_update_stage_with_no_database_still_writes_its_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    path = processing_manifest.update_stage(
        str(tmp_path), "ep.txt", "asr", {"ran": True}, episode_id="ep-1", run_key="job-1"
    )
    assert path is not None and Path(path).exists()


# 4. parked_items


def test_a_parked_item_is_one_row_that_a_second_park_updates_and_a_release_closes(
    db: Engine,
) -> None:
    failures = [{"at": "2026-12-11T09:00:00Z", "exception_type": "X", "message": "m"}]
    assert (
        rows.record_parked(
            "ep-1",
            feed_url=FEED,
            stage="transcription",
            failures=failures,
            parked_at="2026-12-11T10:00:00Z",
        )
        == "written"
    )
    [row] = _all(db, parked_items)
    assert (row.park_key, row.feed_url, row.stage, row.failures, row.released_at) == (
        "ep-1",
        FEED,
        "transcription",
        failures,
        None,
    )
    assert row.parked_at == datetime(2026, 12, 11, 10, tzinfo=timezone.utc)
    assert rows.record_released(["ep-1", "ep-unknown"]) == "written"
    [row] = _all(db, parked_items)
    assert row.released_at is not None
    rows.record_parked(
        "ep-1",
        feed_url=FEED,
        stage="fetch",
        failures=failures * 2,
        parked_at="2026-12-12T10:00:00Z",
    )
    [row] = _all(db, parked_items)
    assert (row.stage, len(row.failures), row.released_at) == ("fetch", 2, None)


def test_commit_batch_park_and_release_write_their_rows_and_the_state_file(
    db: Engine, tmp_path: Path
) -> None:
    episode_park._reset_for_tests()
    log = str(tmp_path / "corpus_incidents.jsonl")
    episode_park.note_failure(
        log, "ep-1", feed_url=FEED, exception_type="Boom", message="x", stage="transcription"
    )
    episode_park.note_passed(log, "ep-2")
    result = episode_park.commit_batch(log, park_after=1)
    assert result["parked"] == ["ep-1"]
    [row] = _all(db, parked_items)
    assert (row.park_key, row.feed_url, row.stage, row.released_at) == (
        "ep-1",
        FEED,
        "transcription",
        None,
    )
    assert row.failures[0]["exception_type"] == "Boom"
    assert episode_park.park(str(tmp_path), ["ep-3"], reason="hangs") == ["ep-3"]
    assert {r.park_key for r in _all(db, parked_items)} == {"ep-1", "ep-3"}
    assert episode_park.release(str(tmp_path), ["ep-1"]) == ["ep-1"]
    released = {r.park_key: r.released_at for r in _all(db, parked_items)}
    assert released["ep-1"] is not None and released["ep-3"] is None
    state = json.loads((tmp_path / "parked_episodes.json").read_text(encoding="utf-8"))
    assert list(state["episodes"]) == ["ep-3"]


def test_park_writes_its_file_with_no_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    assert episode_park.park(str(tmp_path), ["ep-3"], reason="hangs") == ["ep-3"]
    assert (tmp_path / "parked_episodes.json").exists()


# 5. source_events


def test_a_show_event_row_carries_the_event_and_its_runs_and_sources_ids(db: Engine) -> None:
    run_id = _open_run(db)
    source_id, _ = _a_source_and_item(db)
    event = {"ts": "2026-12-11T10:00:00Z", "event_type": "hosts_detected", "hosts": ["A"]}
    assert rows.record_source_event(event, run_key="job-1", rss_url=FEED) == "written"
    [row] = _all(db, source_events)
    assert (row.source_id, row.run_id, row.event) == (source_id, run_id, event)


def test_a_show_event_of_an_unknown_run_has_no_run_id(db: Engine) -> None:
    source_id, _ = _a_source_and_item(db)
    rows.record_source_event({"event_type": "x"}, run_key="nobody", rss_url=FEED)
    rows.record_source_event({"event_type": "x"}, run_key=None, rss_url=FEED)
    assert [(r.source_id, r.run_id) for r in _all(db, source_events)] == [
        (source_id, None),
        (source_id, None),
    ]


def test_a_show_event_of_a_feed_with_no_source_row_is_not_written(db: Engine) -> None:
    assert (
        rows.record_source_event({"event_type": "x"}, run_key="job-1", rss_url=FEED) == "no_source"
    )
    assert (
        rows.record_source_event({"event_type": "x"}, run_key="job-1", rss_url=None) == "no_source"
    )
    assert _all(db, source_events) == []
    assert rows.OUTCOMES["source_events"]["no_source"] == 2


@pytest.fixture
def bound_show(tmp_path: Path) -> Iterator[Path]:
    run_dir = tmp_path / "feeds" / "show" / "run_20261211-100000"
    run_dir.mkdir(parents=True)
    yield run_dir
    show_events.unbind_show()


def test_record_show_event_writes_the_jsonl_line_and_the_row(db: Engine, bound_show: Path) -> None:
    run_id = _open_run(db)
    source_id, _ = _a_source_and_item(db)
    events = show_events.bind_show(bound_show, rss_url=FEED, run_key="job-1")
    assert events is not None
    show_events.record_show_event("hosts_detected", hosts=["A"], source="x")
    [line] = events.read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["hosts"] == ["A"] and "run_key" not in json.loads(line)
    [row] = _all(db, source_events)
    assert (row.source_id, row.run_id, row.event) == (source_id, run_id, json.loads(line))


def test_record_show_event_takes_the_run_key_a_caller_passes(db: Engine, bound_show: Path) -> None:
    run_id = _open_run(db, key="job-2")
    _a_source_and_item(db)
    show_events.bind_show(bound_show, rss_url=FEED)
    show_events.record_show_event("stage_failed", stage="asr", run_key="job-2")
    assert _all(db, source_events)[0].run_id == run_id


def test_record_show_event_with_nothing_bound_writes_neither(db: Engine) -> None:
    show_events.unbind_show()
    show_events.record_show_event("stage_failed", stage="asr", run_key="job-1")
    assert _all(db, source_events) == []


def test_an_error_log_line_never_raises_out_of_the_logging_call_when_strict(
    db: Engine, bound_show: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    _a_source_and_item(db)
    show_events.bind_show(bound_show, rss_url=FEED, run_key="job-1")
    monkeypatch.setenv(ENV_STRICT, "1")

    def broken() -> Engine:
        raise RuntimeError("gone")

    monkeypatch.setattr(engines, "pipeline_rw_engine", broken)
    logging.getLogger("podcast_scraper.some_module").error("a pipeline error")
