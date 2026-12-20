"""The metadata deadline is sized from the transcript the stage reads, under the run's dir (#194).

``job.transcript_path`` is relative to the run's output dir (``episode_processor`` stores
``os.path.relpath(out_path, effective_output_dir)``), and the word count opened it against the
process cwd. Outside the run dir that was always ``OSError``: 0 words, the flat 1200 s, for every
episode, so #1920's scaling never applied and a 30,866-word episode (Common #194, ~1,330 s)
raised DEADLINE EXCEEDED and OVERRAN against 1200 s. Every test here runs from another cwd.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from pathlib import Path
from typing import Any, Iterator, List, Optional
from unittest.mock import Mock, patch

import pytest

from podcast_scraper import config, models
from podcast_scraper.utils import timeout as timeout_mod
from podcast_scraper.workflow import metrics
from podcast_scraper.workflow.stages import processing
from podcast_scraper.workflow.stages.processing import _transcript_word_count
from podcast_scraper.workflow.types import ProcessingJob, ProcessingResources

pytestmark = [pytest.mark.unit]

REL = "transcripts/0001 - ep.txt"


@pytest.fixture
def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A run dir, and a cwd that is not it."""
    run_dir = tmp_path / "output" / "run_x"
    (run_dir / "transcripts").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    return run_dir


def _words(n: int) -> str:
    return " ".join(["word"] * n) + "\n"


def test_a_relative_path_is_counted_under_the_run_dir(run: Path) -> None:
    (run / REL).write_text(_words(20_000), "utf-8")
    assert _transcript_word_count(REL, str(run)) == 20_000


def test_a_dotdot_path_and_an_absolute_path_are_counted(run: Path) -> None:
    (run / REL).write_text(_words(123), "utf-8")
    assert _transcript_word_count(f"../{run.name}/{REL}", str(run)) == 123
    assert _transcript_word_count(str(run / REL), str(run)) == 123


def test_the_count_is_of_the_body_the_stage_sends(run: Path) -> None:
    # D-44: the English body of a translated episode is the canonical <base>.txt, the source
    # language <base>.<lang>.txt. The stage's TIMELINE read takes <base>.txt, then the ad-free base.
    (run / REL).write_text(_words(300), "utf-8")
    (run / "transcripts/0001 - ep.es.txt").write_text(_words(50), "utf-8")
    assert _transcript_word_count(REL, str(run)) == 300
    (run / REL).unlink()
    (run / "transcripts/0001 - ep.adfree.txt").write_text(_words(280), "utf-8")
    assert _transcript_word_count(REL, str(run)) == 280


def test_an_unreadable_transcript_is_zero_not_an_error(run: Path) -> None:
    assert _transcript_word_count(None, str(run)) == 0
    assert _transcript_word_count("", str(run)) == 0
    assert _transcript_word_count("transcripts/missing.txt", str(run)) == 0


# --- through the real call site ------------------------------------------------------------


class _Captured:
    def __init__(self) -> None:
        self.seconds: List[Optional[float]] = []


def _cfg(timeout: Optional[int] = 1200) -> config.Config:
    return config.Config(
        transcription_provider="whisper",
        processing_parallelism=1,
        generate_metadata=True,
        summarization_timeout=timeout,
    )


def _run_stage(run: Path, cfg: config.Config, overrun: bool = False) -> tuple[_Captured, Any]:
    """``process_processing_jobs_concurrent`` on one job whose transcript is ``REL`` under the run
    dir; the heavy work is stubbed, ``timeout_context`` records what it is given."""
    captured = _Captured()

    @contextlib.contextmanager
    def fake_timeout_context(seconds: Any, label: str) -> Iterator[None]:
        captured.seconds.append(seconds)
        yield
        if overrun:
            raise timeout_mod.TimeoutError(f"{label} overran {seconds}s")

    episode = Mock(spec=models.Episode)
    episode.idx = 1
    episode.item = Mock()
    episode.title = "Episode 1"
    job = ProcessingJob(
        episode=episode,
        transcript_path=REL,
        transcript_source="direct_download",
        detected_names=None,
        whisper_model=None,
    )
    resources = ProcessingResources(
        processing_jobs=[job], processing_jobs_lock=None, processing_complete_event=None
    )
    done = threading.Event()
    done.set()
    pm = metrics.Metrics()
    pm.record_stage_outcome = Mock(wraps=pm.record_stage_outcome)  # type: ignore[method-assign]
    feed = models.RssFeed(title="T", items=[], base_url="https://example.com", authors=[])
    with (
        patch.object(timeout_mod, "timeout_context", fake_timeout_context),
        patch.object(processing, "metadata_stage", Mock(call_generate_metadata=Mock())),
        patch(
            "podcast_scraper.workflow.helpers.get_episode_id_from_episode",
            return_value=("ep-1", None),
        ),
    ):
        processing.process_processing_jobs_concurrent(
            processing_resources=resources,
            feed=feed,
            cfg=cfg,
            effective_output_dir=str(run),
            run_suffix=None,
            feed_metadata=Mock(),
            host_detection_result=Mock(cached_hosts=[]),
            pipeline_metrics=pm,
            summary_provider=None,
            transcription_complete_event=done,
            should_serialize_mps=False,
        )
    return captured, pm


def test_the_stage_is_given_the_scaled_deadline(run: Path) -> None:
    (run / REL).write_text(_words(20_000), "utf-8")
    captured, _pm = _run_stage(run, _cfg())
    assert captured.seconds == [3000]


def test_a_disabled_deadline_is_never_observed(run: Path) -> None:
    (run / REL).write_text(_words(20_000), "utf-8")
    captured, _pm = _run_stage(run, _cfg(None))
    assert not [s for s in captured.seconds if s is not None and s > 0]


def test_an_overrun_reports_the_deadline_it_was_given(
    run: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (run / REL).write_text(_words(20_000), "utf-8")
    caplog.set_level(logging.WARNING, logger=processing.__name__)
    captured, pm = _run_stage(run, _cfg(), overrun=True)
    assert captured.seconds == [3000]
    overran = [r.getMessage() for r in caplog.records if "OVERRAN" in r.getMessage()]
    assert len(overran) == 1 and "OVERRAN its 3000s deadline" in overran[0], overran
    degraded = [c for c in pm.record_stage_outcome.call_args_list if c.args[2:3] == ("degraded",)]
    assert len(degraded) == 1
    assert degraded[0].kwargs["detail"] == {"deadline_seconds": 3000}
