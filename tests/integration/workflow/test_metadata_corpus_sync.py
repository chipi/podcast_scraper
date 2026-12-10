"""The metadata stage syncs an episode's transcript documents (w-public), and a strict failure
fails the episode's metadata."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Iterator

import pytest

from podcast_scraper.db import corpus_writer
from podcast_scraper.workflow import metadata_generation
from podcast_scraper.workflow.metrics import Metrics
from podcast_scraper.workflow.helpers import get_episode_id_from_episode
from podcast_scraper.workflow.worklist_report import (
    reset_worklist_report,
    rss_guid,
    WorklistReport,
)

_tests_dir = Path(__file__).parent.parent.parent
if str(_tests_dir) not in sys.path:
    sys.path.insert(0, str(_tests_dir))
_spec = importlib.util.spec_from_file_location("parent_conftest", _tests_dir / "conftest.py")
assert _spec is not None and _spec.loader is not None
parent_conftest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parent_conftest)

TRANSCRIPT = "transcripts/0001 - Episode_Title.txt"


def _generate(output_dir: Path, pipeline_metrics: object = None, **overrides: object) -> object:
    cfg = parent_conftest.create_test_config(
        output_dir=str(output_dir), generate_metadata=True, metadata_format="json", **overrides
    )
    return metadata_generation.generate_episode_metadata(
        pipeline_metrics=pipeline_metrics,
        feed=parent_conftest.create_test_feed(),
        episode=parent_conftest.create_test_episode(),
        feed_url=parent_conftest.TEST_FEED_URL,
        cfg=cfg,
        output_dir=str(output_dir),
        transcript_file_path=TRANSCRIPT,
        transcript_source="whisper_transcription",
    )


@pytest.mark.integration
@pytest.mark.critical_path
def test_the_metadata_stage_syncs_the_written_metadata_and_its_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, Path, str, list]] = []
    monkeypatch.setattr(
        corpus_writer,
        "sync_episode",
        lambda meta, transcript, change_kind, written: calls.append(
            (meta, transcript, change_kind, list(written))
        ),
    )
    metadata_path = _generate(tmp_path)
    assert calls == [(Path(str(metadata_path)), tmp_path / TRANSCRIPT, "retranscribed", [])]
    assert calls[0][0].is_file()


@pytest.mark.integration
@pytest.mark.critical_path
def test_the_context_digest_is_on_disk_when_the_sync_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sync stores the ``context`` sidecar only when the file beside the metadata exists
    (``podcast_modules.import_item_sidecars``): a digest written after it never reaches the rows
    (database, 2026-12-07: rh6's nightly episode aa8b54e2 had the file and no row)."""
    seen: list[bool] = []

    def sync(meta: Path, transcript: Path, change_kind: str, written: object) -> str:
        seen.append(meta.with_name(meta.name.replace(".metadata.json", ".context.json")).is_file())
        return "written"

    monkeypatch.setattr(corpus_writer, "sync_episode", sync)
    _generate(tmp_path)
    assert seen == [True]


@pytest.mark.integration
@pytest.mark.critical_path
def test_a_strict_sync_failure_fails_the_episodes_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(meta: Path, transcript: Path, change_kind: str, written: object) -> str:
        raise corpus_writer.SyncFailed("corpus write refused")

    monkeypatch.setattr(corpus_writer, "sync_episode", fail)
    assert _generate(tmp_path) is None


def _strict_failure(
    monkeypatch: pytest.MonkeyPatch, *, deferred: bool
) -> tuple[Metrics, list[str]]:
    """``sync_episode`` raising ``SyncFailed`` as under ``PODCAST_CORPUS_WRITE_STRICT``: after
    keeping the item to try again (a refused lease, ``deferred``) or not (a refused row). Returns
    the metrics and the manifest-block calls the run makes."""
    monkeypatch.setattr(corpus_writer, "_DEFERRED", {})

    def fail(meta: Path, transcript: Path, change_kind: str, written: object) -> str:
        if deferred:
            corpus_writer._defer(meta, transcript, change_kind)
        raise corpus_writer.SyncFailed("corpus write lease_refused")

    blocks: list[str] = []
    monkeypatch.setattr(corpus_writer, "sync_episode", fail)
    monkeypatch.setattr(
        metadata_generation,
        "_write_downstream_manifest_blocks",
        lambda **kw: blocks.append(str(kw["episode_id"])),
    )
    return Metrics(), blocks


def _status(metrics: Metrics) -> tuple[str, str | None]:
    (status,) = metrics.episode_statuses
    return status.status, status.stage


@pytest.fixture(autouse=True)
def _fresh_worklist() -> Iterator[None]:
    """The work list is per process: leave none requested for the next test."""
    yield
    reset_worklist_report()


def _requested(*ids: str) -> WorklistReport:
    """A fresh work list requesting ``ids``; the test episode's id when none is given."""
    if not ids:
        episode = parent_conftest.create_test_episode()
        ids = (get_episode_id_from_episode(episode, parent_conftest.TEST_FEED_URL)[0],)
    report = reset_worklist_report()
    report.request(ids)
    return report


@pytest.mark.integration
@pytest.mark.critical_path
def test_a_deferred_strict_sync_still_runs_the_post_sync_steps_and_counts_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUT-L1 (rh6 replay d71e3768): a refused lease defers the item to the end-of-run retry;
    under strict the manifest blocks, metrics and statuses were skipped. Its work-list completion
    waits for the retry: it is not done until the sync lands."""
    metrics, blocks = _strict_failure(monkeypatch, deferred=True)
    report = _requested()
    metadata_path = _generate(tmp_path, pipeline_metrics=metrics)

    assert metadata_path is not None and Path(str(metadata_path)).is_file()
    assert len(blocks) == 1
    assert metrics.metadata_files_generated == 1
    assert _status(metrics) == ("ok", "metadata_written")
    assert list(corpus_writer._DEFERRED) == [str(metadata_path)]
    guid = rss_guid(parent_conftest.create_test_episode())
    assert metrics.corpus_sync_deferred == {str(metadata_path): (blocks[0], guid)}
    assert report.completed == set()


@pytest.mark.integration
def test_an_episode_whose_sync_lands_is_completed_in_the_work_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(corpus_writer, "sync_episode", lambda *a, **kw: "written")
    report = _requested()
    assert _generate(tmp_path, pipeline_metrics=Metrics()) is not None
    assert report.completed == report.requested


@pytest.mark.integration
@pytest.mark.critical_path
def test_a_strict_sync_failure_not_deferred_runs_the_post_sync_steps_and_fails_the_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metrics, blocks = _strict_failure(monkeypatch, deferred=False)
    report = _requested()

    assert _generate(tmp_path, pipeline_metrics=metrics) is None
    assert len(blocks) == 1
    assert metrics.metadata_files_generated == 1
    assert _status(metrics) == ("failed", "metadata_written")
    assert metrics.corpus_sync_deferred == {}
    assert report.completed == set()


@pytest.mark.integration
@pytest.mark.critical_path
def test_at_the_runs_end_a_deferred_episode_that_lands_stays_ok_and_one_left_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rule 2 of CUT-L1: ok when the end-of-run retry lands it, failed only when it goes to
    ``DEFERRED_FILE``; completed in the work list only when it lands (by either id)."""
    from podcast_scraper.workflow import orchestration

    metrics = Metrics()
    report = _requested("guid-a", "ep-b")
    landed, left = str(tmp_path / "a.metadata.json"), str(tmp_path / "b.metadata.json")
    for episode_id in ("ep-a", "ep-b"):
        metrics.update_episode_status(episode_id=episode_id, status="ok", stage="metadata_written")
    metrics.corpus_sync_deferred.update({landed: ("ep-a", "guid-a"), left: ("ep-b", None)})

    def flush(run_dir: str, *, retry: bool = True) -> int:
        (Path(run_dir) / corpus_writer.DEFERRED_FILE).write_text(
            '{"metadata": "%s", "transcript": null, "change_kind": "retranscribed"}\n' % left,
            encoding="utf-8",
        )
        return 1

    monkeypatch.setattr(corpus_writer, "flush_deferred", flush)
    orchestration._flush_corpus_deferred(str(tmp_path), metrics)

    by_id = {s.episode_id: (s.status, s.error_type) for s in metrics.episode_statuses}
    assert by_id == {"ep-a": ("ok", None), "ep-b": ("failed", "CorpusSyncDeferred")}
    assert report.completed == {"guid-a"}


@pytest.mark.integration
@pytest.mark.critical_path
def test_a_relabel_only_run_with_gi_and_kg_off_reports_no_artifact_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GI, KG and bridge files an earlier run left beside the metadata are not this run's: under
    rows the sync then keeps the item's rows (corpus_writer.sync_rows)."""
    seen: list[list[Path]] = []
    monkeypatch.setattr(
        corpus_writer,
        "sync_episode",
        lambda meta, transcript, change_kind, written=(): seen.append(list(written)),
    )
    metadata_path = Path(str(_generate(tmp_path)))
    for suffix in (".gi.json", ".kg.json", ".bridge.json"):
        metadata_path.with_name(metadata_path.name.replace(".metadata.json", suffix)).write_text(
            "{}", encoding="utf-8"
        )
    seen.clear()
    _generate(tmp_path, pipeline_stage="relabel_only", generate_gi=False, generate_kg=False)
    assert seen == [[]]
