"""Batch 5 row 47 (a): a job's metadata names the job's own episode, whatever its index.

stages/transcription.py and stages/processing.py found a job's Episode by
``next(ep for ep in episodes if ep.idx == job.idx)``. A reprocess run before 2026-09-19 gave a
work-list drawn from several runs repeated indices (eb43e8da2's 08-25 case: idx 1-16 twice), so
two jobs at one index both got the first Episode there: episode G's record was written with
episode B's transcript and media (9 such records on prod, 2026-12-29). 11213135c made the index
unique per run, but nothing holds it unique. A job carries its Episode; that is the one used.
"""

from __future__ import annotations

import queue
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest

from podcast_scraper.workflow import helpers, metrics
from podcast_scraper.workflow.stages import transcription

pytestmark = [pytest.mark.unit]

STAGES = Path(transcription.__file__).parent


def _episode(idx: int, title: str) -> Any:
    return SimpleNamespace(idx=idx, title=title)


def test_a_job_with_its_episode_gets_that_episode_whatever_the_index() -> None:
    g, b = _episode(14, "episode g"), _episode(14, "episode b")
    assert helpers.episode_of_job(SimpleNamespace(idx=14, episode=b), [g, b]) is b
    assert helpers.episode_of_job(SimpleNamespace(idx=14, episode=g), [g, b]) is g


def test_without_its_episode_a_unique_index_still_finds_it() -> None:
    g, b = _episode(14, "episode g"), _episode(15, "episode b")
    assert helpers.episode_of_job(SimpleNamespace(idx=15, episode=None), [g, b]) is b


def test_without_its_episode_a_repeated_index_finds_none() -> None:
    g, b = _episode(14, "episode g"), _episode(14, "episode b")
    assert helpers.episode_of_job(SimpleNamespace(idx=14, episode=None), [g, b]) is None


def test_the_detected_names_are_the_jobs_own_episodes() -> None:
    g, b = _episode(14, "episode g"), _episode(14, "episode b")
    args = [(g, *[None] * 6, ["g's host"]), (b, *[None] * 6, ["b's host"])]
    assert helpers.download_args_of(b, args) is args[1]
    assert helpers.download_args_of(_episode(14, "other"), args) is None


def test_each_jobs_metadata_names_its_own_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    g, b = _episode(14, "episode g"), _episode(14, "episode b")
    jobs: "queue.Queue[Any]" = queue.Queue()
    for ep in (g, b):
        jobs.put(SimpleNamespace(idx=14, episode=ep))
    resources: Any = SimpleNamespace(transcription_jobs=jobs, transcription_provider=None)
    cfg: Any = SimpleNamespace(transcribe_missing=True, dry_run=False, generate_metadata=True)
    named: List[str] = []
    none: Any = None

    def metadata(**kwargs: Any) -> None:
        named.append(kwargs["episode"].title)

    monkeypatch.setattr(transcription, "_authorise_transcription_spend", lambda job, cfg: True)
    monkeypatch.setattr(transcription, "_hosts_for_episode", lambda result, job: set())
    monkeypatch.setattr(
        transcription, "transcribe_media_to_text", lambda *a, **k: (True, "t.txt", 0)
    )
    monkeypatch.setattr(transcription.metadata_stage, "call_generate_metadata", metadata)
    transcription.process_transcription_jobs(
        resources, [], [g, b], none, cfg, "out", None, none, none, metrics.Metrics()
    )
    assert named == ["episode g", "episode b"]


@pytest.mark.parametrize("module", ["transcription.py", "processing.py"])
def test_no_stage_finds_an_episode_by_its_index(module: str) -> None:
    source = (STAGES / module).read_text(encoding="utf-8")
    assert not re.findall(r"\.idx\s*==\s*(job\.)?idx\b", source)
