"""A failed corpus index build fails the run: an ERROR naming the step and a non-zero exit.

The index still builds in a subprocess (a native Arrow crash must not take the parent down), and
the rest of finalize still runs; what changed is that the parent no longer reports the failure as
"non-fatal". The nightly's path only: the child's exit code, the subprocess runner's log, and the
multi-feed finalize and CLI.
"""

from __future__ import annotations

import logging
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock, patch

import pytest

from podcast_scraper import cli, config, stage_hooks
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL
from podcast_scraper.search import reindex
from podcast_scraper.workflow import corpus_operations
from podcast_scraper.workflow.corpus_operations import MultiFeedFeedResult
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import (  # noqa: F401
    over_rows,
    over_served_rows,
)


pytestmark = pytest.mark.unit


def _errors(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


# (a) the child process -------------------------------------------------------------------------


def test_child_exits_non_zero_when_the_index_build_reported_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``index_corpus`` turns a build exception or a lock give-up into ``stats.errors`` and
    returns normally; the child used to exit 0 over that, so the parent saw a clean build."""
    stats = SimpleNamespace(errors=["two-tier index build: boom", "second"])
    cfg = MagicMock()
    cfg.model_copy.return_value = cfg
    with (
        patch.object(reindex, "_load_cfg", return_value=cfg),
        patch("podcast_scraper.search.indexer.index_corpus", return_value=stats),
        caplog.at_level(logging.INFO),
    ):
        code = reindex.main([str(tmp_path), "--config-json", "unused.json"])
    assert code != 0
    assert any(
        "corpus index" in m and "2 error(s)" in m and "boom" in m for m in _errors(caplog)
    ), _errors(caplog)


def test_child_exits_zero_when_the_index_build_had_no_errors(tmp_path: Path) -> None:
    cfg = MagicMock()
    cfg.model_copy.return_value = cfg
    with (
        patch.object(reindex, "_load_cfg", return_value=cfg),
        patch(
            "podcast_scraper.search.indexer.index_corpus",
            return_value=SimpleNamespace(errors=[]),
        ),
    ):
        assert reindex.main([str(tmp_path), "--config-json", "unused.json"]) == 0


# (b) the subprocess runner ---------------------------------------------------------------------


@pytest.fixture
def _pipeline_rw(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, "postgresql://u:p@db/corpus")


def _fake_cfg() -> Any:
    return SimpleNamespace(model_dump=lambda mode=None: {"vector_search": True})


@pytest.mark.usefixtures("_pipeline_rw")
@pytest.mark.parametrize(
    ("returncode", "wanted"),
    [(1, "exited 1"), (-signal.SIGKILL, "killed by signal 9")],
)
def test_runner_logs_a_failed_child_at_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    returncode: int,
    wanted: str,
) -> None:
    """The text "Corpus index subprocess exited" is what a prod alert matches: it stays, and the
    line is an ERROR without "(non-fatal)". A negative return code names the signal."""
    monkeypatch.setattr(
        reindex.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=returncode)
    )
    with caplog.at_level(logging.WARNING, logger=reindex.logger.name):
        assert reindex.run_index_in_subprocess("/corpus", _fake_cfg()) is False
    errors = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.ERROR and "Corpus index subprocess exited" in r.getMessage()
    ]
    assert len(errors) == 1, [(r.levelname, r.getMessage()) for r in caplog.records]
    assert wanted in errors[0]
    assert "non-fatal" not in errors[0]


@pytest.mark.usefixtures("_pipeline_rw")
def test_runner_logs_a_timeout_at_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _raise_timeout(*a: Any, **k: Any) -> None:
        raise subprocess.TimeoutExpired(cmd="reindex", timeout=1.0)

    monkeypatch.setattr(reindex.subprocess, "run", _raise_timeout)
    with caplog.at_level(logging.WARNING, logger=reindex.logger.name):
        assert reindex.run_index_in_subprocess("/corpus", _fake_cfg(), timeout=1.0) is False
    errors = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.ERROR and "subprocess timed out after" in r.getMessage()
    ]
    assert len(errors) == 1, [(r.levelname, r.getMessage()) for r in caplog.records]
    assert "non-fatal" not in errors[0]


# (c) multi-feed: finalize, then the CLI --------------------------------------------------------


class _Cfg(SimpleNamespace):
    def model_copy(self, update: Any) -> "_Cfg":
        return _Cfg(**{**vars(self), **update})


def _finalize_batch(corpus: Path, *, index_ok: bool) -> Any:
    cfg: Any = _Cfg(vector_search=True, rss_url="https://feeds.example/a.xml")
    result = MultiFeedFeedResult(
        feed_url="https://feeds.example/a.xml",
        ok=True,
        error=None,
        episodes_processed=1,
        finished_at="2026-11-25T12:00:00Z",
    )
    with (
        patch("podcast_scraper.workflow.orchestration._maybe_spawn_enrichment_after_pipeline"),
        patch("podcast_scraper.corpus_delta.compute_corpus_delta", side_effect=OSError("no")),
        patch("podcast_scraper.search.reindex.run_index_in_subprocess", return_value=index_ok),
        patch("podcast_scraper.search.groupings.build_topic_clusters_for_corpus"),
        patch.object(stage_hooks, "corpus_indexed"),
    ):
        return corpus_operations.finalize_multi_feed_batch(str(corpus), cfg, [result])


@pytest.mark.usefixtures("over_served_rows")
def test_batch_finalize_reports_a_failed_index_and_logs_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        summary = _finalize_batch(tmp_path, index_ok=False)
    assert summary["corpus_index"] == "failed"
    failed = [m for m in _errors(caplog) if "Parent corpus vector index did not complete" in m]
    assert len(failed) == 1, _errors(caplog)
    assert "non-fatal" not in failed[0]


@pytest.mark.usefixtures("over_served_rows")
def test_batch_finalize_marks_nothing_when_the_index_built(tmp_path: Path) -> None:
    assert "corpus_index" not in _finalize_batch(tmp_path, index_ok=True)


_MULTI_ARGV = [
    "https://a.example/feed.xml",
    "--rss",
    "https://b.example/feed.xml",
    "--max-episodes",
    "1",
]


def _run_multi_feed_cli(corpus: Path, summary_doc: Any) -> int:
    def fake_run(cfg: config.Config) -> tuple[int, str]:
        return (1, "ok")

    with (
        patch.object(cli, "_validate_ffmpeg"),
        patch.object(cli, "_validate_python_version"),
        patch("podcast_scraper.cli_hooks.batch_completed", return_value=True),
        patch("podcast_scraper.workflow.worklist_report.log_worklist_outcome"),
        patch(
            "podcast_scraper.workflow.corpus_operations.finalize_multi_feed_batch",
            return_value=summary_doc,
        ),
    ):
        return cli.main([*_MULTI_ARGV, "--output-dir", str(corpus)], run_pipeline_fn=fake_run)


def test_cli_multi_feed_exits_1_after_its_summary_when_the_corpus_index_failed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        code = _run_multi_feed_cli(tmp_path, {"corpus_index": "failed"})
    assert code == 1
    messages = [r.getMessage() for r in caplog.records]
    errors = _errors(caplog)
    assert errors[-1] == "Multi-feed run finished with a failed corpus index (above)"
    assert next(i for i, m in enumerate(messages) if "Multi-feed run summary" in m) < (
        messages.index(errors[-1])
    )


def test_cli_multi_feed_exits_0_when_the_corpus_index_built(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        assert _run_multi_feed_cli(tmp_path, {"overall_ok": True}) == 0
    assert not [m for m in _errors(caplog) if "corpus index" in m]
