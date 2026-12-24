"""A failed corpus index build fails the run: an ERROR naming the step and a non-zero exit.

The index still builds in a subprocess (a native Arrow crash must not take the parent down), and
the rest of finalize still runs; what changed is that the parent no longer reports the failure as
"non-fatal". One test per caller of the build: the child's exit code, the subprocess runner's log,
the multi-feed finalize / CLI / service, the single-feed finalize / CLI, the interim checkpoint
thread, and the ``index`` verb.
"""

from __future__ import annotations

import logging
import signal
import subprocess
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import MagicMock, patch

import pytest

from podcast_scraper import cli, config, service as service_module, stage_hooks
from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL
from podcast_scraper.search import cli_handlers, reindex
from podcast_scraper.workflow import corpus_operations, orchestration
from podcast_scraper.workflow.corpus_operations import MultiFeedFeedResult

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


def test_batch_finalize_reports_a_failed_index_and_logs_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        summary = _finalize_batch(tmp_path, index_ok=False)
    assert summary["corpus_index"] == "failed"
    failed = [m for m in _errors(caplog) if "Parent corpus vector index did not complete" in m]
    assert len(failed) == 1, _errors(caplog)
    assert "non-fatal" not in failed[0]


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


# (d) service -----------------------------------------------------------------------------------


@patch("podcast_scraper.cli_hooks.batch_completed", return_value=True)
@patch("podcast_scraper.service.workflow.run_pipeline")
@patch("podcast_scraper.service.workflow.apply_log_level")
def test_service_multi_feed_fails_when_the_corpus_index_failed(
    _mock_apply_log: MagicMock,
    mock_run_pipeline: MagicMock,
    _mock_hooks: MagicMock,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_run_pipeline.return_value = (1, "ok")
    cfg = config.Config.model_validate(
        {
            "rss_urls": ["https://a.example/feed.xml", "https://b.example/feed.xml"],
            "output_dir": str(tmp_path),
            "max_episodes": 1,
            "user_agent": "test",
            "timeout": 30,
        }
    )
    with (
        patch.object(
            service_module,
            "finalize_multi_feed_batch",
            return_value={"corpus_index": "failed"},
        ),
        caplog.at_level(logging.ERROR, logger="podcast_scraper.service"),
    ):
        result = service_module.run(cfg)

    assert result.success is False
    assert result.error == "corpus index failed"
    assert result.episodes_processed == 2
    assert result.multi_feed_summary == {"corpus_index": "failed"}
    assert any("corpus index build failed" in m for m in _errors(caplog)), _errors(caplog)


def _single_feed_service_run(tmp_path: Path, *, index_fails: bool) -> Any:
    from podcast_scraper.workflow.index_outcome import note_index_failed

    def run_pipeline(*_a: Any, **_k: Any) -> Any:
        if index_fails:
            note_index_failed("corpus index build failed for the test")
        return 1, "ok"

    cfg = config.Config.model_validate(
        {
            "rss_url": "https://a.example/feed.xml",
            "output_dir": str(tmp_path),
            "max_episodes": 1,
            "user_agent": "test",
            "timeout": 30,
        }
    )
    with (
        patch("podcast_scraper.service.workflow.apply_log_level"),
        patch("podcast_scraper.service.workflow.run_pipeline", side_effect=run_pipeline),
    ):
        return service_module.run(cfg)


def test_service_single_feed_fails_when_the_corpus_index_failed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR, logger="podcast_scraper.service"):
        result = _single_feed_service_run(tmp_path, index_fails=True)

    assert result.success is False
    assert result.error == "corpus index failed"
    assert result.episodes_processed == 1
    assert any("corpus index build failed" in m for m in _errors(caplog)), _errors(caplog)


def test_service_single_feed_forgets_an_earlier_runs_failed_index(tmp_path: Path) -> None:
    """The outcome is process-wide: a long-lived service's next run starts clean."""
    assert _single_feed_service_run(tmp_path / "a", index_fails=True).success is False
    result = _single_feed_service_run(tmp_path / "b", index_fails=False)
    assert result.success is True and result.error is None


# (e) single-feed -------------------------------------------------------------------------------


def _finalize_single_feed(tmp_path: Path, *, index_result: bool, **cfg_overrides: Any) -> MagicMock:
    """Run the real ``_finalize_pipeline`` over a vector-search config; return the mock that
    stands for the fingerprint-manifest write."""
    from podcast_scraper.workflow import metrics

    cfg = config.Config.model_validate(
        {
            "rss_url": "https://example.com/feed.xml",
            "dry_run": False,
            "run_id": "test-run",
            "vector_search": True,
            **cfg_overrides,
        }
    )
    delta = MagicMock(is_empty=False)
    delta.changed_metadata_relpaths.return_value = ["a.metadata.json"]
    with (
        patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary") as gen,
        patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline"),
        patch("podcast_scraper.workflow.orchestration._log_episode_results"),
        patch("podcast_scraper.workflow.orchestration._maybe_build_topic_clusters_after_index"),
        patch("podcast_scraper.workflow.orchestration._compute_corpus_delta_safe") as delta_fn,
        patch("podcast_scraper.search.indexer.maybe_index_corpus", return_value=index_result),
        patch("podcast_scraper.stage_hooks.corpus_indexed"),
        patch("podcast_scraper.corpus_delta.write_fingerprint_manifest") as manifest,
    ):
        gen.return_value = (5, "Summary")
        delta_fn.return_value = delta
        orchestration._finalize_pipeline(
            cfg,
            5,
            SimpleNamespace(temp_dir=None),
            str(tmp_path),
            "testrun",
            metrics.Metrics(),
            [MagicMock()],
            None,
            None,
            None,
            None,
        )
    return manifest


def _index_failed() -> bool:
    from podcast_scraper.workflow.index_outcome import index_failed

    return index_failed()


def test_single_feed_finalize_reports_a_failed_index_and_writes_no_manifest(
    tmp_path: Path,
) -> None:
    from podcast_scraper.workflow.index_outcome import reset_index_outcome

    reset_index_outcome()
    manifest = _finalize_single_feed(tmp_path, index_result=False)
    manifest.assert_not_called()
    assert _index_failed() is True


def test_single_feed_finalize_keeps_the_manifest_after_a_built_index(tmp_path: Path) -> None:
    from podcast_scraper.workflow.index_outcome import reset_index_outcome

    reset_index_outcome()
    manifest = _finalize_single_feed(tmp_path, index_result=True)
    manifest.assert_called_once()
    assert _index_failed() is False


def test_single_feed_finalize_does_not_fail_a_run_that_never_attempted_an_index(
    tmp_path: Path,
) -> None:
    """``skip_auto_vector_index`` (a batch child) makes ``maybe_index_corpus`` return False with
    no subprocess: not attempted is not failed."""
    from podcast_scraper.workflow.index_outcome import reset_index_outcome

    reset_index_outcome()
    _finalize_single_feed(tmp_path, index_result=False, skip_auto_vector_index=True)
    assert _index_failed() is False


def _run_single_feed_cli(out: Path, *, index_failed: bool) -> int:
    def fake_run(cfg: config.Config) -> tuple[int, str]:
        if index_failed:
            from podcast_scraper.workflow.index_outcome import note_index_failed

            note_index_failed("corpus index: boom")
        return (1, "ok")

    with patch.object(cli, "_validate_ffmpeg"), patch.object(cli, "_validate_python_version"):
        return cli.main(
            [
                "https://example.com/feed.xml",
                "--output-dir",
                str(out),
                "--max-episodes",
                "1",
            ],
            run_pipeline_fn=fake_run,
        )


def test_cli_single_feed_exits_1_when_the_corpus_index_failed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        code = _run_single_feed_cli(tmp_path, index_failed=True)
    assert code == 1
    assert _errors(caplog)[-1] == "Run finished with a failed corpus index (above)"


def test_cli_single_feed_exits_0_when_the_corpus_index_built(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        assert _run_single_feed_cli(tmp_path, index_failed=False) == 0
    assert not [m for m in _errors(caplog) if "corpus index" in m]


def _single_feed_summary_on_disk(tmp_path: Path, *, index_failed: bool) -> dict[str, Any]:
    """A single-feed run into a corpus (``feeds/`` under the output dir) refreshes
    ``corpus_run_summary.json`` as a batch does."""
    import json

    (tmp_path / "feeds").mkdir()
    _run_single_feed_cli(tmp_path, index_failed=index_failed)
    path = tmp_path / corpus_operations.CORPUS_RUN_SUMMARY_FILE
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return doc


def test_single_feed_run_summary_says_overall_not_ok_after_a_failed_index(
    tmp_path: Path,
) -> None:
    on_disk = _single_feed_summary_on_disk(tmp_path, index_failed=True)
    assert on_disk["overall_ok"] is False
    assert on_disk["corpus_index"] == "failed"
    assert [f["ok"] for f in on_disk["feeds"]] == [True]


def test_single_feed_run_summary_is_unchanged_when_the_index_built(tmp_path: Path) -> None:
    on_disk = _single_feed_summary_on_disk(tmp_path, index_failed=False)
    assert on_disk["overall_ok"] is True
    assert "corpus_index" not in on_disk


# (f) interim checkpoint thread -----------------------------------------------------------------


def _interim_worker(
    index_result: bool, caplog: pytest.LogCaptureFixture, **cfg_overrides: Any
) -> Any:
    from podcast_scraper.workflow import metrics

    pipeline_metrics = metrics.Metrics()
    cfg = config.Config.model_validate(
        {
            "rss_url": "https://example.com/feed.xml",
            "vector_search": True,
            "interim_index_checkpoint_every_episodes": 1,
            **cfg_overrides,
        }
    )
    mgr = orchestration._InterimCheckpointManager(cfg, "/corpus", pipeline_metrics)
    with (
        patch("podcast_scraper.search.indexer.maybe_index_corpus", return_value=index_result),
        caplog.at_level(logging.INFO),
    ):
        mgr._run_index_worker()
    return pipeline_metrics


def test_interim_worker_logs_error_and_counts_no_success_for_a_failed_index(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipeline_metrics = _interim_worker(False, caplog)
    assert any("interim-checkpoint" in m and "index" in m for m in _errors(caplog)), _errors(caplog)
    assert pipeline_metrics.interim_index_checkpoint_success == 0
    assert pipeline_metrics.interim_index_checkpoint_failures == 1


def test_interim_worker_counts_a_built_index_as_a_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipeline_metrics = _interim_worker(True, caplog)
    assert not _errors(caplog)
    assert pipeline_metrics.interim_index_checkpoint_success == 1


def test_interim_worker_does_not_call_an_unattempted_index_a_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipeline_metrics = _interim_worker(False, caplog, skip_auto_vector_index=True)
    assert not _errors(caplog)
    assert pipeline_metrics.interim_index_checkpoint_success == 1
    assert pipeline_metrics.interim_index_checkpoint_failures == 0


# (g) the ``index`` verb ------------------------------------------------------------------------


def _run_index_verb(tmp_path: Path, errors: List[str]) -> int:
    stats = SimpleNamespace(
        errors=errors,
        episodes_scanned=0,
        episodes_skipped_unchanged=0,
        episodes_reindexed=0,
        vectors_upserted=0,
    )
    args = Namespace(
        output_dir=str(tmp_path),
        vector_index_path=None,
        embedding_model=None,
        vector_index_types=None,
        stats=False,
        rebuild=False,
    )
    with patch.object(cli_handlers, "index_corpus", return_value=stats):
        return cli_handlers.run_index_cli(args, logging.getLogger("t_index_verb"))


def test_index_verb_exits_non_zero_and_logs_error_when_the_build_reported_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        code = _run_index_verb(tmp_path, ["two-tier index build: boom"])
    assert code != cli_handlers.EXIT_SUCCESS
    assert code == cli_handlers.EXIT_INDEX_FAILED
    assert any("boom" in m for m in _errors(caplog)), _errors(caplog)


def test_index_verb_exits_0_when_the_build_had_no_errors(tmp_path: Path) -> None:
    assert _run_index_verb(tmp_path, []) == cli_handlers.EXIT_SUCCESS


# the run summary says why the run failed ----------------------------------------------------------


def _summary_on_disk(corpus: Path) -> Any:
    import json

    path = corpus / corpus_operations.CORPUS_RUN_SUMMARY_FILE
    return json.loads(path.read_text(encoding="utf-8"))


def test_run_summary_file_says_overall_not_ok_after_a_failed_index(tmp_path: Path) -> None:
    """The summary is written before the index runs, so a failed build rewrites it: a reader of
    the file (or its ``corpus_meta`` row) must not see ``overall_ok: true`` over a search index
    that did not build."""
    returned = _finalize_batch(tmp_path, index_ok=False)
    on_disk = _summary_on_disk(tmp_path)
    assert on_disk["overall_ok"] is False
    assert on_disk["corpus_index"] == "failed"
    assert [f["ok"] for f in on_disk["feeds"]] == [True]
    assert returned["overall_ok"] is False
    assert returned["corpus_index"] == "failed"


def test_run_summary_file_is_unchanged_when_the_index_built(tmp_path: Path) -> None:
    returned = _finalize_batch(tmp_path, index_ok=True)
    on_disk = _summary_on_disk(tmp_path)
    assert on_disk["overall_ok"] is True
    assert "corpus_index" not in on_disk
    assert returned["overall_ok"] is True


def test_the_last_structured_summary_log_line_carries_the_failed_index(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The workbench reads the LAST ``corpus_multi_feed_summary:`` line of a job log."""
    import json

    with caplog.at_level(logging.INFO):
        _finalize_batch(tmp_path, index_ok=False)
    lines = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("corpus_multi_feed_summary: ")
    ]
    assert lines
    last = json.loads(lines[-1].split(": ", 1)[1])
    assert last["overall_ok"] is False
    assert last["corpus_index"] == "failed"


# ``index`` verb: no derivations over an index that did not build --------------------------------


def _run_index_verb_with_clusters(tmp_path: Path, errors: List[str]) -> Any:
    stats = SimpleNamespace(
        errors=errors,
        episodes_scanned=0,
        episodes_skipped_unchanged=0,
        episodes_reindexed=0,
        vectors_upserted=0,
    )
    args = Namespace(
        output_dir=str(tmp_path),
        vector_index_path=None,
        embedding_model=None,
        vector_index_types=None,
        stats=False,
        rebuild=False,
        with_clusters=True,
    )
    with (
        patch.object(cli_handlers, "index_corpus", return_value=stats),
        patch("podcast_scraper.search.groupings.build_topic_clusters_for_corpus") as clusters,
        patch.object(stage_hooks, "corpus_indexed") as hook,
    ):
        code = cli_handlers.run_index_cli(args, logging.getLogger("t_index_verb_clusters"))
    return code, clusters, hook


def test_index_verb_skips_clusters_and_the_hook_when_the_build_reported_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        code, clusters, hook = _run_index_verb_with_clusters(tmp_path, ["two-tier index build: x"])
    clusters.assert_not_called()
    hook.assert_not_called()
    assert code == cli_handlers.EXIT_INDEX_FAILED
    skipped = [
        r
        for r in caplog.records
        if r.levelno == logging.INFO
        and "skipped" in r.getMessage()
        and "clusters" in r.getMessage()
    ]
    assert len(skipped) == 1, [(r.levelname, r.getMessage()) for r in caplog.records]


def test_index_verb_still_runs_clusters_and_the_hook_when_the_build_was_clean(
    tmp_path: Path,
) -> None:
    code, clusters, hook = _run_index_verb_with_clusters(tmp_path, [])
    clusters.assert_called_once()
    hook.assert_called_once()
    assert code == cli_handlers.EXIT_SUCCESS
