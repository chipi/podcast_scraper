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
    content_items,
    corpus_incidents,
    ingestion_runs as runs_table,
    parked_items,
    processing_manifests,
    processing_stages,
    run_item_outcomes,
    source_events,
)
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL, normalize_url
from podcast_scraper.models import Episode
from podcast_scraper.utils.corpus_incidents import append_corpus_incident
from podcast_scraper.utils.reason_text import cap_reason
from podcast_scraper.workflow import (
    episode_park,
    episode_processor,
    orchestration,
    processing_manifest,
    run_key as run_keys,
    show_events,
)
from tests.unit.podcast_scraper.db.test_corpus_writer import (
    _empty_corpus,
    _metadata,
    _write,
    BASE,
)
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401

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
def test_a_failing_write_is_counted_logged_and_raised_only_when_strict(
    table: str,
    strict: str,
    db: Engine,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Item 46: the readers read these rows, so under the strict setting (prod's) a row not
    written raises instead of leaving state silently missing."""

    def broken() -> Engine:
        raise RuntimeError("the database is gone")

    monkeypatch.setattr(engines, "pipeline_rw_engine", broken)
    monkeypatch.setenv(ENV_STRICT, strict)
    rows.OUTCOMES.clear()
    with caplog.at_level("ERROR", logger=rows.__name__):
        if strict:
            with pytest.raises(RuntimeError, match="the database is gone"):
                WRITERS[table]()
        else:
            assert WRITERS[table]() == "failed"
    assert rows.OUTCOMES[table]["failed"] == 1
    errors = [r for r in caplog.records if r.levelname == "ERROR" and r.name == rows.__name__]
    assert len(errors) == 1
    assert table in errors[0].getMessage() and "the database is gone" in errors[0].getMessage()


def test_a_constraint_violation_is_a_counted_failure_raised_when_strict(
    db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rows.record_incident(_incident(category=None)) == "failed"
    monkeypatch.setenv(ENV_STRICT, "1")
    with pytest.raises(Exception, match="category"):
        rows.record_incident(_incident(category=None))
    assert _all(db, corpus_incidents) == []
    assert rows.OUTCOMES["corpus_incidents"]["failed"] == 2


def test_strict_and_a_failing_row_write_the_incident_file_then_raise(
    db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> Engine:
        raise RuntimeError("the database is gone")

    monkeypatch.setattr(engines, "pipeline_rw_engine", broken)
    monkeypatch.setenv(ENV_STRICT, "1")
    log = tmp_path / "corpus_incidents.jsonl"
    with pytest.raises(RuntimeError, match="the database is gone"):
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


def test_a_batch_reads_its_incidents_after_the_mark_it_took_at_its_start(db: Engine) -> None:
    """Item 46: the batch's window is the rows after its high-water mark, not file bytes; the
    episode's index is held, so an incident with no episode id is still told apart."""
    rows.record_incident(_incident(episode_id="before"))
    mark = rows.incident_high_water()
    assert mark is not None and mark > 0
    rows.record_incident(_incident(episode_id=None, episode_idx=4, category="soft"))
    rows.record_incident(_incident(episode_id="ep-2", episode_idx=None))
    after = rows.incidents_after(mark)
    assert [(r["episode_id"], r["episode_idx"], r["category"]) for r in after] == [
        (None, 4, "soft"),
        ("ep-2", None, "hard"),
    ]
    assert set(after[0]) == {
        "scope",
        "category",
        "stage",
        "exception_type",
        "message",
        "feed_url",
        "episode_id",
        "episode_idx",
    }


def test_the_high_water_mark_is_zero_on_an_empty_table_and_none_without_a_database(
    db: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rows.incident_high_water() == 0
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    assert rows.incident_high_water() is None


@pytest.mark.usefixtures("over_rows")
def test_finalize_rolls_the_batch_up_from_the_rows_after_its_mark(
    db: Engine, tmp_path: Path
) -> None:
    from podcast_scraper.workflow import corpus_operations

    log = str(tmp_path / "corpus_incidents.jsonl")
    append_corpus_incident(
        log,
        scope="episode",
        category="hard",
        message="old",
        exception_type="X",
        feed_url=FEED,
        episode_id="ep-old",
    )
    mark = rows.incident_high_water()
    append_corpus_incident(
        log,
        scope="episode",
        category="policy",
        message="new",
        exception_type="Y",
        feed_url=FEED,
        episode_idx=7,
    )
    append_corpus_incident(
        log,
        scope="episode",
        category="policy",
        message="new",
        exception_type="Y",
        feed_url=FEED,
        episode_idx=8,
    )
    # The file is truncated: the rows, not its bytes, are the window.
    Path(log).write_text("", encoding="utf-8")
    cfg = config.Config(rss=FEED, output_dir=str(tmp_path))
    summary = corpus_operations.finalize_multi_feed_batch(
        str(tmp_path), cfg, [], incident_log_path=log, incident_high_water=mark
    )
    inc = summary["batch_incidents"]
    assert inc["window_after_incident_id"] == mark
    assert inc["lines_in_window"] == 2
    assert inc["episode_incidents_unique"] == {"policy": 2, "soft": 0, "hard": 0}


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


RUN_DIR_KEY = "run_20261212-120000"


def _refused_episode() -> Episode:
    item = ET.Element("item")
    ET.SubElement(item, "guid").text = "guid-1"
    return Episode(
        idx=1,
        title="Un episodio",
        title_safe="Un_episodio",
        item=item,
        transcript_urls=[],
        media_url="https://cdn.example/ep.mp3",
        media_type="audio/mpeg",
    )


def test_a_refusal_in_a_run_with_no_run_id_is_written_under_the_runs_own_key(
    db: Engine, tmp_path: Path
) -> None:
    """Item 46 (database and ingestion, 2026-12-12): without --run-id the run's row is keyed by its
    run directory's name (``orchestration._run_key``); the refusal passed ``cfg.run_id`` (None),
    found no run and wrote nothing. Its detail also lacked ``requested``, which the skip gate
    compares with the language declared now."""
    run_id = _open_run(db, key=RUN_DIR_KEY)
    cfg = config.Config(rss=FEED, output_dir=str(tmp_path))
    run_keys.bind_run(RUN_DIR_KEY)
    try:
        episode_processor._record_language_refusal(
            _refused_episode(), cfg, "reads as English", detected="en"
        )
    finally:
        run_keys.bind_run(None)
    [row] = _all(db, run_item_outcomes)
    assert (row.run_id, row.outcome) == (run_id, "language_refused")
    assert row.detail["requested"] == episode_processor.primary_language(
        episode_processor.transcription_language(cfg) or ""
    )
    assert (row.detail["detected"], row.detail["title"]) == ("en", "Un episodio")


def test_an_incident_in_a_run_with_no_run_id_is_written_under_the_runs_own_key(
    db: Engine, tmp_path: Path
) -> None:
    run_id = _open_run(db, key=RUN_DIR_KEY)
    cfg = config.Config(
        rss=FEED,
        output_dir=str(tmp_path),
        incident_log_path=str(tmp_path / "corpus_incidents.jsonl"),
    )
    run_keys.bind_run(RUN_DIR_KEY)
    try:
        job = SimpleNamespace(episode=None, idx=0)
        episode_processor._append_preprocessing_incident(cfg, job, message="ffmpeg failed")  # type: ignore[arg-type]
    finally:
        run_keys.bind_run(None)
    [row] = _all(db, corpus_incidents)
    assert row.run_id == run_id


def test_the_run_key_is_the_run_id_else_the_bound_runs_and_none_once_unbound() -> None:
    with_id = SimpleNamespace(run_id="job-7")
    without = SimpleNamespace(run_id=None)
    run_keys.bind_run(RUN_DIR_KEY)
    try:
        assert (run_keys.run_key_of(with_id), run_keys.run_key_of(without)) == (
            "job-7",
            RUN_DIR_KEY,
        )
    finally:
        run_keys.bind_run(None)
    assert run_keys.run_key_of(without) is None


def test_a_run_binds_its_key_at_its_start_and_clears_it_at_its_end(tmp_path: Path) -> None:
    cfg = config.Config(rss=FEED, output_dir=str(tmp_path / "run_20261212-130000"))
    seen: list[Any] = []
    _cfg, run_dir, *_rest = orchestration._begin_run(cfg)
    try:
        seen.append(run_keys.run_key_of(SimpleNamespace(run_id=None)))
    finally:
        orchestration._end_run_bindings()
    assert seen == [orchestration._run_key(cfg, run_dir)]
    assert run_keys.run_key_of(SimpleNamespace(run_id=None)) is None


def _refusal_cfg(tmp_path: Path, language: str = "es") -> config.Config:
    return config.Config(rss=FEED, output_dir=str(tmp_path), language_override=language)


def test_the_skip_gate_reads_the_refusal_row_under_the_language_declared_now(
    db: Engine, tmp_path: Path
) -> None:
    """Item 46: with a database the gate reads the newest refusal row; no record file is read."""
    _open_run(db, key=RUN_DIR_KEY)
    cfg = _refusal_cfg(tmp_path)
    episode = _refused_episode()
    run_keys.bind_run(RUN_DIR_KEY)
    try:
        episode_processor._record_language_refusal(episode, cfg, "reads as English", detected="en")
    finally:
        run_keys.bind_run(None)
    for f in (tmp_path / ".language_refusals").glob("*.json"):
        f.unlink()
    found = episode_processor._still_refused(episode, cfg)
    assert found is not None and found.startswith("run_item_outcomes language_refused")
    assert episode_processor._still_refused(episode, _refusal_cfg(tmp_path, "fr")) is None


def test_a_refusal_file_with_no_row_still_refuses_with_a_database(
    db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Database, 2026-12-12 (R1): a refusal written before item 46 that migration 0079 could not
    tie to an episode id has only its file; the gate still refuses, so the DGX is not asked."""
    cfg = _refusal_cfg(tmp_path)
    episode = _refused_episode()
    monkeypatch.delenv(ENV_PIPELINE_RW_URL)
    episode_processor._record_language_refusal(episode, cfg, "legacy", detected="en")
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, str(db.url.render_as_string(hide_password=False)))
    engines.reset_engines()
    assert _all(db, run_item_outcomes) == []
    found = episode_processor._still_refused(episode, cfg)
    assert found is not None and found.endswith(".json")
    assert episode_processor._still_refused(episode, _refusal_cfg(tmp_path, "fr")) is None


def test_a_refusal_row_decides_over_its_file(db: Engine, tmp_path: Path) -> None:
    """The row is the record when there is one: a newer refusal under another language decides,
    whatever the file says."""
    _open_run(db, key=RUN_DIR_KEY)
    episode = _refused_episode()
    run_keys.bind_run(RUN_DIR_KEY)
    try:
        episode_processor._record_language_refusal(
            episode, _refusal_cfg(tmp_path, "fr"), "reads as Spanish", detected="es"
        )
    finally:
        run_keys.bind_run(None)
    digest_files = list((tmp_path / ".language_refusals").glob("*.json"))
    assert len(digest_files) == 1
    digest_files[0].write_text(json.dumps({"requested": "es"}), encoding="utf-8")
    assert episode_processor._still_refused(episode, _refusal_cfg(tmp_path, "es")) is None


def test_the_skip_gate_finds_no_refusal_for_an_episode_never_refused(
    db: Engine, tmp_path: Path
) -> None:
    assert episode_processor._still_refused(_refused_episode(), _refusal_cfg(tmp_path)) is None


def test_the_skip_gate_reads_the_record_file_without_a_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    cfg = _refusal_cfg(tmp_path)
    episode_processor._record_language_refusal(_refused_episode(), cfg, "x", detected="en")
    found = episode_processor._still_refused(_refused_episode(), cfg)
    assert found is not None and found.endswith(".json")


def test_corpus_status_lists_each_sources_newest_run_and_its_failures_from_the_rows(
    db: Engine, tmp_path: Path
) -> None:
    """Item 46 (database, 2026-12-12): per source, not per feed directory, whose files today's
    runs do not write; the feed URL is the newest item's stated one."""
    from podcast_scraper.utils import filesystem
    from podcast_scraper.workflow import corpus_operations

    with db.begin() as conn:
        source_id = _source(conn, ingestion_runs.run_source_natural_id(FEED) or "", title="Show A")
        _item(conn, source_id, "1", natural_id="ep-1", source_attrs={"feed_rss_url": FEED})
        _source(conn, "podcast:quiet", title="Quiet")
    _open_run(db, key="old")
    rows.record_run_outcomes("old", FEED, {"ep-9": {"status": "failed", "error_message": "old"}})
    _open_run(db, key="new")
    rows.record_run_outcomes(
        "new",
        FEED,
        {
            "ep-1": {"status": "failed", "error_message": "boom " * 60},
            "ep-2": {"status": "ok"},
        },
    )
    status = corpus_operations.collect_corpus_status(str(tmp_path))
    assert "feeds_subdirs" not in status
    by_id = {src["natural_id"]: src for src in status["sources"]}
    shown = by_id[ingestion_runs.run_source_natural_id(FEED)]
    assert (shown["title"], shown["run"], shown["failed_episodes"]) == ("Show A", "new", 1)
    # Capped by the one rule for an error text (audit D24): its start and its end both kept.
    assert len(shown["sample_error"]) <= 200
    assert shown["sample_error"] == cap_reason("boom " * 60, 200)
    assert (shown["rss_url"], shown["dir"]) == (FEED, filesystem.feed_workspace_dirname(FEED))
    assert shown["run_status"] == "running" and shown["run_at"]
    quiet = by_id["podcast:quiet"]
    assert (quiet["run"], quiet["failed_episodes"], quiet["rss_url"], quiet["dir"]) == (
        None,
        0,
        None,
        None,
    )
    text = corpus_operations.format_corpus_status_text(status)
    assert "Sources (newest run):" in text and "failed_episodes=1" in text


def test_corpus_status_keeps_the_feed_directories_without_a_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.workflow import corpus_operations

    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    (tmp_path / "feeds" / "a").mkdir(parents=True)
    status = corpus_operations.collect_corpus_status(str(tmp_path))
    assert [row["dir"] for row in status["feeds_subdirs"]] == ["a"]
    assert "sources" not in status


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


def test_the_items_metadata_sync_fills_the_item_id_of_its_earlier_stages(
    db: Engine, tmp_path: Path
) -> None:
    """Stages written before the item's row (asr, diarization, ...) had a NULL item_id that nothing
    filled (batch 4 item 42): the sync that creates the row fills it, for that episode only."""
    from podcast_scraper.db.corpus_writer import sync_episode

    rows.record_stage("item:42", "asr", {"ran": True}, run_key=None, rss_url=None)
    rows.record_stage("item:42", "diarization", {"ran": True}, run_key=None, rss_url=None)
    rows.record_stage("item:43", "asr", {"ran": True}, run_key=None, rss_url=None)
    assert [r.item_id for r in _all(db, processing_stages)] == [None, None, None]

    transcript = _write(tmp_path, BASE + ".txt", "Raw one.\n")
    assert sync_episode(_metadata(tmp_path, "item:42"), transcript) == "written"

    with db.connect() as conn:
        item_id = conn.execute(
            select(content_items.c.item_id).where(content_items.c.natural_id == "item:42")
        ).scalar_one()
    by_episode = {(r.detail["episode_id"], r.stage): r.item_id for r in _all(db, processing_stages)}
    assert by_episode == {
        ("item:42", "asr"): item_id,
        ("item:42", "diarization"): item_id,
        ("item:43", "asr"): None,
    }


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


def _stage(stage: str, cost: Optional[float], **extra: Any) -> dict[str, Any]:
    return {"ran": True, "method_version": f"{stage}-1", "cost_usd": cost, **extra}


def test_update_stage_merges_each_block_into_the_episodes_row_and_writes_the_file_from_it(
    db: Engine, tmp_path: Path
) -> None:
    """Item 46: a stage's block is merged into the row; flags merge and drop, and cost and
    composition are recomputed over every block held, as the file writer did."""
    (tmp_path / "transcripts").mkdir()
    rel = "transcripts/e.txt"
    processing_manifest.update_stage(
        str(tmp_path),
        rel,
        "asr",
        _stage("asr", 0.5),
        episode_id="ep-1",
        feed_id=FEED,
        run_id="r1",
        quality_flags=["asr_failover", "asr_partly_unpunctuated"],
    )
    processing_manifest.update_stage(
        str(tmp_path),
        rel,
        "summary",
        _stage("summary", 0.25),
        episode_id="ep-1",
        drop_flags=["asr_partly_unpunctuated"],
    )
    doc = rows.manifest_of("ep-1", processing_manifest.run_dir_of(str(tmp_path)))
    assert doc is not None
    assert set(doc["stages"]) == {"asr", "summary"}
    assert doc["quality_flags"] == ["asr_failover"]
    assert doc["cost_usd_total"] == 0.75
    assert doc["pipeline_composition_version"] == processing_manifest.pipeline_composition_version(
        ["asr", "summary"]
    )
    assert (doc["feed_id"], doc["run_id"]) == (FEED, "r1")
    on_disk = json.loads((tmp_path / "transcripts/e.manifest.json").read_text(encoding="utf-8"))
    assert on_disk == doc
    assert processing_manifest.read_stage(str(tmp_path), rel, "asr", episode_id="ep-1") == _stage(
        "asr", 0.5
    )
    assert [r.stage for r in _all(db, processing_stages)] == ["asr", "summary"]


def test_a_stage_written_again_replaces_its_block_and_keeps_the_others(
    db: Engine, tmp_path: Path
) -> None:
    (tmp_path / "transcripts").mkdir()
    rel = "transcripts/e.txt"
    for block in (_stage("asr", 0.5), _stage("summary", 0.25), _stage("asr", 0.1, model="m2")):
        stage = block["method_version"].split("-")[0]
        processing_manifest.update_stage(str(tmp_path), rel, stage, block, episode_id="ep-1")
    doc = rows.manifest_of("ep-1", processing_manifest.run_dir_of(str(tmp_path)))
    assert doc is not None
    assert doc["stages"]["asr"]["model"] == "m2"
    assert doc["cost_usd_total"] == 0.35


def test_a_new_run_directory_starts_its_own_manifest_row(db: Engine, tmp_path: Path) -> None:
    """Database, 2026-12-12 (A1): a manifest is per run directory, as its file is; a later run's
    roll-ups do not take in an earlier run's stages."""
    first, second = tmp_path / "run_1", tmp_path / "run_2"
    for run in (first, second):
        (run / "transcripts").mkdir(parents=True)
    rel = "transcripts/e.txt"
    processing_manifest.update_stage(str(first), rel, "asr", _stage("asr", 0.5), episode_id="ep-1")
    processing_manifest.update_stage(
        str(first), rel, "summary", _stage("summary", 0.25), episode_id="ep-1"
    )
    processing_manifest.update_stage(str(second), rel, "asr", _stage("asr", 0.1), episode_id="ep-1")
    one = rows.manifest_of("ep-1", "run_1")
    two = rows.manifest_of("ep-1", "run_2")
    assert one is not None and two is not None
    assert (set(one["stages"]), one["cost_usd_total"]) == ({"asr", "summary"}, 0.75)
    assert (set(two["stages"]), two["cost_usd_total"]) == ({"asr"}, 0.1)
    assert processing_manifest.read_stage(str(second), rel, "summary", episode_id="ep-1") is None
    assert len(_all(db, processing_manifests)) == 2


def test_read_stage_reads_the_row_not_a_file_left_behind(db: Engine, tmp_path: Path) -> None:
    (tmp_path / "transcripts").mkdir()
    rel = "transcripts/e.txt"
    (tmp_path / "transcripts/e.manifest.json").write_text(
        json.dumps({"stages": {"asr": {"from": "file"}}}), encoding="utf-8"
    )
    assert processing_manifest.read_stage(str(tmp_path), rel, "asr", episode_id="ep-9") is None
    assert processing_manifest.read_stage(str(tmp_path), rel, "asr") == {"from": "file"}


def test_a_stage_with_no_episode_id_keeps_the_file_and_writes_no_manifest_row(
    db: Engine, tmp_path: Path
) -> None:
    (tmp_path / "transcripts").mkdir()
    rel = "transcripts/e.txt"
    assert processing_manifest.update_stage(str(tmp_path), rel, "asr", _stage("asr", 0.5))
    assert (tmp_path / "transcripts/e.manifest.json").exists()
    assert _all(db, processing_manifests) == []


# 4. parked_items


def test_a_park_entry_is_one_row_a_second_park_updates_and_a_release_closes(
    db: Engine,
) -> None:
    failures = [{"at": "2026-12-11T09:00:00Z", "exception_type": "X", "message": "m"}]

    def park(episodes: dict[str, Any]) -> str:
        episodes["ep-1"] = {
            "feed_url": FEED,
            "failures": failures,
            "parked_at": "2026-12-11T10:00:00Z",
        }
        return "done"

    assert rows.apply_park_state(park) == "done"
    [row] = _all(db, parked_items)
    assert (row.park_key, row.feed_url, row.stage, row.failures, row.released_at) == (
        "ep-1",
        FEED,
        "transcription",
        failures,
        None,
    )
    assert row.parked_at == datetime(2026, 12, 11, 10, tzinfo=timezone.utc)
    assert rows.park_entries() == {
        "ep-1": {"feed_url": FEED, "failures": failures, "parked_at": "2026-12-11T10:00:00Z"}
    }
    rows.apply_park_state(lambda episodes: episodes.pop("ep-1"))
    [row] = _all(db, parked_items)
    assert row.released_at is not None
    assert rows.park_entries() == {}

    def repark(episodes: dict[str, Any]) -> None:
        episodes["ep-1"] = {
            "feed_url": FEED,
            "failures": [{**failures[0], "stage": "fetch"}] * 2,
            "parked_at": "2026-12-12T10:00:00Z",
        }

    rows.apply_park_state(repark)
    [row] = _all(db, parked_items)
    assert (row.stage, len(row.failures), row.released_at) == ("fetch", 2, None)


def _batch(log: str, *, failed: list[str], passed: list[str]) -> dict[str, Any]:
    for eid in failed:
        episode_park.note_failure(
            log, eid, feed_url=FEED, exception_type="Boom", message="x", stage="transcription"
        )
    for eid in passed:
        episode_park.note_passed(log, eid)
    return episode_park.commit_batch(log, park_after=2)


def test_counting_reaches_the_threshold_from_the_rows_across_batches(
    db: Engine, tmp_path: Path
) -> None:
    """Item 46 (database's test): a failure below the threshold is a row (``parked_at`` NULL), so
    the next batch counts on from it and parks, with no state file to read."""
    episode_park._reset_for_tests()
    log = str(tmp_path / "corpus_incidents.jsonl")
    assert _batch(log, failed=["ep-1"], passed=["ep-2"])["parked"] == []
    [row] = _all(db, parked_items)
    assert (row.park_key, row.parked_at, len(row.failures)) == ("ep-1", None, 1)
    (tmp_path / "parked_episodes.json").unlink()
    assert _batch(log, failed=["ep-1"], passed=["ep-2"])["parked"] == ["ep-1"]
    [row] = _all(db, parked_items)
    assert row.parked_at is not None and len(row.failures) == 2
    assert episode_park.parked_entry(log, "ep-1") is not None


def test_a_pass_clears_the_count_from_the_rows(db: Engine, tmp_path: Path) -> None:
    episode_park._reset_for_tests()
    log = str(tmp_path / "corpus_incidents.jsonl")
    _batch(log, failed=["ep-1"], passed=["ep-2"])
    assert len(_all(db, parked_items)) == 1
    result = _batch(log, failed=[], passed=["ep-1"])
    assert result["cleared"] == ["ep-1"]
    assert _all(db, parked_items) == []
    assert episode_park.list_episodes(str(tmp_path))["episodes"] == {}


def test_releasing_an_unknown_id_changes_nothing_and_is_not_a_failed_write(
    db: Engine, tmp_path: Path
) -> None:
    rows.OUTCOMES.clear()
    assert episode_park.park(str(tmp_path), ["ep-3"], reason="hangs") == ["ep-3"]
    with pytest.raises(KeyError, match="ep-nope"):
        episode_park.release(str(tmp_path), ["ep-3", "ep-nope"])
    [row] = _all(db, parked_items)
    assert row.released_at is None
    assert rows.OUTCOMES["parked_items"]["failed"] == 0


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


def _feed() -> dict[str, Any]:
    from podcast_scraper.workflow.metadata_generation import generate_feed_id

    return {"feed_id": generate_feed_id(FEED)}


def test_the_show_fold_reads_the_newest_runs_events_from_the_rows(
    db: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 46: the fold takes the source's newest runs from ``source_events``, each named by its
    run key, newest first; a file left in ``show_events`` is not read."""
    from podcast_scraper.workflow import show_metadata

    monkeypatch.setattr(show_metadata, "RECENT_RUNS", 2)
    _a_source_and_item(db)
    for key in ("run-a", "run-b", "run-c"):
        _open_run(db, key=key)
    rows.record_source_event({"event_type": "x", "ts": "1"}, run_key="run-a", rss_url=FEED)
    rows.record_source_event(
        {"event_type": "hosts_detected", "ts": "2", "hosts": ["Ann"]}, run_key="run-b", rss_url=FEED
    )
    rows.record_source_event({"event_type": "x", "ts": "3"}, run_key="run-c", rss_url=FEED)
    rows.record_source_event(
        {"event_type": "transcript_refused", "ts": "4"}, run_key="run-b", rss_url=FEED
    )
    (tmp_path / "show_events").mkdir()
    (tmp_path / "show_events" / "run-z.jsonl").write_text(
        json.dumps({"event_type": "x", "ts": "9"}) + "\n", encoding="utf-8"
    )
    folded = show_metadata._fold_events(tmp_path, _feed())
    assert [(r["run"], r["events"]) for r in folded["runs"]] == [
        ("run-b", {"hosts_detected": 1, "transcript_refused": 1}),
        ("run-c", {"x": 1}),
    ]
    assert folded["runs"][0]["first_event"] == "2" and folded["runs"][0]["last_event"] == "4"
    assert [d["hosts"] for d in folded["host_detections"]] == [["Ann"]]
    assert folded["transcripts_refused"] == 1


def test_runs_rank_by_their_newest_events_time_not_its_id(db: Engine) -> None:
    """0079 inserts the history after any live rows: an older event with a higher id still reads
    older, and a run's events read in time order."""
    source_id, _ = _a_source_and_item(db)
    old_run, new_run = _open_run(db, key="run-old"), _open_run(db, key="run-new")
    with db.begin() as c:
        for run_id, ts in (
            (new_run, "2026-12-12T10:00:00+00:00"),
            (old_run, "2026-11-02T00:00:00+00:00"),
            (old_run, "2026-11-01T00:00:00+00:00"),
        ):
            c.execute(
                source_events.insert().values(
                    source_id=source_id, run_id=run_id, event={"ts": ts}, created_at=ts
                )
            )
    from podcast_scraper.db.ingestion_runs import run_source_natural_id

    ranked = rows.recent_source_events(run_source_natural_id(FEED) or "", 5)
    assert [(name, [e["ts"][:10] for e in evs]) for name, evs in ranked] == [
        ("run-new", ["2026-12-12"]),
        ("run-old", ["2026-11-01", "2026-11-02"]),
    ]


def test_events_of_no_known_run_are_one_group(db: Engine, tmp_path: Path) -> None:
    from podcast_scraper.workflow import show_metadata

    _a_source_and_item(db)
    rows.record_source_event({"event_type": "x", "ts": "1"}, run_key="nobody", rss_url=FEED)
    rows.record_source_event({"event_type": "y", "ts": "2"}, run_key=None, rss_url=FEED)
    folded = show_metadata._fold_events(tmp_path, _feed())
    assert [(r["run"], r["events"]) for r in folded["runs"]] == [(None, {"x": 1, "y": 1})]


def test_the_show_fold_reads_the_files_without_a_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.workflow import show_metadata

    monkeypatch.delenv(ENV_PIPELINE_RW_URL, raising=False)
    (tmp_path / "show_events").mkdir()
    (tmp_path / "show_events" / "run-z.jsonl").write_text(
        json.dumps({"event_type": "x", "ts": "9"}) + "\n", encoding="utf-8"
    )
    folded = show_metadata._fold_events(tmp_path, _feed())
    assert [r["run"] for r in folded["runs"]] == ["run-z"]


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


def test_the_latest_refusal_is_the_newest_by_time_not_by_id(db: Engine) -> None:
    """0079 inserts a refusal file's history after the live rows, with the file's own time: an
    older refusal then has the higher id than a newer live one, and was read as the latest (the
    fable advisor's review, 2026-12-14). The newest by time wins; the id breaks a tie."""
    from sqlalchemy import insert

    run_id = _open_run(db)
    with db.begin() as conn:
        for when, said in (
            (datetime(2026, 12, 10, tzinfo=timezone.utc), "live, newer"),
            (datetime(2026, 1, 1, tzinfo=timezone.utc), "file, older"),
        ):
            conn.execute(
                insert(run_item_outcomes).values(
                    run_id=run_id,
                    outcome="language_refused",
                    detail={"episode_id": "ep-9", "detail": said},
                    created_at=when,
                )
            )
    assert rows.latest_refusal("ep-9") == {"episode_id": "ep-9", "detail": "live, newer"}
