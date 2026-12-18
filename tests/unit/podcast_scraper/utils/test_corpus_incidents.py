"""Unit tests for corpus incident JSONL helper (GitHub #557)."""

import json
from pathlib import Path

import pytest

from podcast_scraper.utils.corpus_incidents import append_corpus_incident

pytestmark = [pytest.mark.unit, pytest.mark.module_utils]


def test_append_corpus_incident_writes_jsonl(tmp_path: Path) -> None:
    log_path = str(tmp_path / "corpus_incidents.jsonl")
    append_corpus_incident(
        log_path,
        scope="episode",
        category="policy",
        message="skip: too large",
        exception_type="PolicySkip",
        stage="transcription",
        feed_url="https://example.com/feed.xml",
        episode_id="ep-1",
        episode_idx=3,
    )
    append_corpus_incident(
        log_path,
        scope="feed",
        category="hard",
        message="boom",
        exception_type="RuntimeError",
        feed_url="https://example.com/other.xml",
    )
    lines = Path(log_path).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    row0 = json.loads(lines[0])
    assert row0["scope"] == "episode"
    assert row0["category"] == "policy"
    assert row0["exception_type"] == "PolicySkip"
    assert row0["stage"] == "transcription"
    assert row0["feed_url"] == "https://example.com/feed.xml"
    assert row0["episode_id"] == "ep-1"
    assert row0["episode_idx"] == 3
    row1 = json.loads(lines[1])
    assert row1["scope"] == "feed"
    assert row1["category"] == "hard"
    assert "episode_id" not in row1


def test_append_corpus_incident_noop_when_path_empty() -> None:
    append_corpus_incident(
        "",
        scope="feed",
        category="soft",
        message="x",
        exception_type="ValueError",
    )


class _RowsDown:
    def begin(self) -> None:
        raise ConnectionError("pipeline database unreachable")


def _rows_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured pipeline database whose row write fails, under prod's strict setting."""
    from podcast_scraper.db import engines, operations_rows

    monkeypatch.setenv("PODCAST_CORPUS_WRITE_STRICT", "1")
    monkeypatch.setattr(operations_rows, "pipeline_is_configured", lambda: True)
    monkeypatch.setattr(engines, "pipeline_rw_engine", lambda: _RowsDown())


def test_a_batch_feeds_failed_incident_row_is_logged_with_its_feed_and_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Batch 3 item 46: a multi-feed batch's per-feed handler (row_may_raise=False) goes on to the
    next feed when the incident's row is not written; the failure is an ERROR naming the feed and
    the incident's kind (database's ruling, 2026-12-17), and the incident is still in the JSONL."""
    _rows_fail(monkeypatch)
    log_path = tmp_path / "corpus_incidents.jsonl"
    url = "https://example.com/feed-that-failed.xml"
    with caplog.at_level("ERROR", logger="podcast_scraper.db.operations_rows"):
        append_corpus_incident(
            str(log_path),
            scope="feed",
            category="hard",
            message="boom",
            exception_type="RuntimeError",
            stage="pipeline",
            feed_url=url,
            row_may_raise=False,
        )
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert any(
        "corpus_incidents row not written" in m and url in m and "(feed, hard, pipeline)" in m
        for m in errors
    ), errors
    [line] = log_path.read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["feed_url"] == url


def test_an_incident_row_that_may_raise_raises_under_the_strict_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default (every other writer): under the strict setting a failed row raises."""
    _rows_fail(monkeypatch)
    with pytest.raises(ConnectionError):
        append_corpus_incident(
            str(tmp_path / "corpus_incidents.jsonl"),
            scope="feed",
            category="hard",
            message="boom",
            exception_type="RuntimeError",
            feed_url="https://example.com/feed.xml",
        )
