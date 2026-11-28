"""The sequential transcription loop (``process_transcription_jobs``, the dry-run path) lets an
open ADR-122 fuse raised by an episode's metadata halt the batch, as the processing stage does,
instead of recording one failed episode and going on to the next."""

from __future__ import annotations

import queue
from types import SimpleNamespace
from typing import Any

import pytest

from podcast_scraper.providers.resilience import ResilienceFuseOpenError
from podcast_scraper.workflow import metrics
from podcast_scraper.workflow.stages import transcription

pytestmark = [pytest.mark.unit]


def test_an_open_fuse_from_an_episodes_metadata_halts_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs: "queue.Queue[Any]" = queue.Queue()
    for idx in (1, 2):
        jobs.put(SimpleNamespace(idx=idx))
    resources: Any = SimpleNamespace(transcription_jobs=jobs, transcription_provider=None)
    cfg: Any = SimpleNamespace(transcribe_missing=True, dry_run=False, generate_metadata=True)
    episodes: Any = [SimpleNamespace(idx=1), SimpleNamespace(idx=2)]
    calls: list[int] = []
    none: Any = None

    def metadata(**kwargs: Any) -> None:
        calls.append(kwargs["episode"].idx)
        raise ResilienceFuseOpenError("the endpoint did not recover")

    monkeypatch.setattr(transcription, "_authorise_transcription_spend", lambda job, cfg: True)
    monkeypatch.setattr(transcription, "_hosts_for_episode", lambda result, job: set())
    monkeypatch.setattr(
        transcription, "transcribe_media_to_text", lambda *a, **k: (True, "t.txt", 0)
    )
    monkeypatch.setattr(transcription.metadata_stage, "call_generate_metadata", metadata)
    with pytest.raises(ResilienceFuseOpenError):
        transcription.process_transcription_jobs(
            resources, [], episodes, none, cfg, "out", None, none, none, metrics.Metrics()
        )
    assert calls == [1]
