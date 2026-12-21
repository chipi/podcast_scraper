"""The feed's authors reach the speaker stage on every path that runs it (P9-FAP).

The speaker stage reads a feed's stated host from its authors when the episode's own host list is
empty ("Mark Galeotti" on In Moscow's Shadows, whose stored host list is empty and whose
``itunes:author`` names him). The replay that measured that rule handed the authors in directly;
production never did, because neither the TranscriptionJob nor the native-roster call carried
them. Each path is driven through its real entry point here, with a real ``RssFeed`` or a real
``Episode``.
"""

from __future__ import annotations

import queue
import xml.etree.ElementTree as ET
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from podcast_scraper import config as config_module, models, stage_hooks
from podcast_scraper.models.entities import Episode, TranscriptionJob
from podcast_scraper.workflow import episode_processor as epx, metrics
from podcast_scraper.workflow.stages import transcription

pytestmark = [pytest.mark.unit]

AUTHORS = ["Mark Galeotti"]

_NAMED = """WEBVTT

00:00:00.000 --> 00:00:09.000
<v Mark>Welcome to In Moscow's Shadows. Today, the security services and the war.</v>

00:00:09.000 --> 00:00:15.000
<v Anna>Thanks, Mark. Glad to be here, this is something I think about a lot.</v>
"""


def _episode() -> Any:
    return Episode(
        idx=1,
        title="The Security Services",
        title_safe="security-services",
        item=ET.Element("item"),
        transcript_urls=[("http://feed.example/t.vtt", "text/vtt")],
    )


def _feed(authors: List[str]) -> Any:
    return models.RssFeed(title="In Moscow's Shadows", items=[], base_url="x", authors=authors)


def test_a_transcription_job_has_a_feed_authors_field() -> None:
    job = TranscriptionJob(idx=1, ep_title="t", ep_title_safe="t", temp_media="m")
    assert job.feed_authors is None


def test_the_sequential_transcription_loop_puts_the_feeds_authors_on_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs: "queue.Queue[Any]" = queue.Queue()
    jobs.put(SimpleNamespace(idx=1, feed_hosts=None, feed_authors=None))
    resources: Any = SimpleNamespace(transcription_jobs=jobs, transcription_provider=None)
    cfg: Any = SimpleNamespace(transcribe_missing=True, dry_run=False, generate_metadata=False)
    seen: List[Any] = []

    def transcribe(job: Any, *a: Any, **k: Any) -> Any:
        seen.append(job.feed_authors)
        return True, "t.txt", 0

    monkeypatch.setattr(transcription, "_authorise_transcription_spend", lambda job, cfg: True)
    monkeypatch.setattr(transcription, "_hosts_for_episode", lambda result, job: set())
    monkeypatch.setattr(transcription, "transcribe_media_to_text", transcribe)
    none: Any = None
    episodes: Any = [SimpleNamespace(idx=1)]
    transcription.process_transcription_jobs(
        resources,
        [],
        episodes,
        _feed(AUTHORS),
        cfg,
        "out",
        None,
        none,
        none,
        metrics.Metrics(),
    )
    assert seen == [AUTHORS]


def test_the_concurrent_transcription_loop_puts_the_feeds_authors_on_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from podcast_scraper.workflow.types import ProcessingResources, TranscriptionResources

    jobs: "queue.Queue[Any]" = queue.Queue()
    jobs.put(SimpleNamespace(idx=1, feed_hosts=None, feed_authors=None))
    resources = TranscriptionResources(
        transcription_provider=None,
        temp_dir=None,
        transcription_jobs=jobs,
        transcription_jobs_lock=None,
        saved_counter_lock=None,
    )
    cfg = config_module.Config(
        rss="https://feed.example/rss", transcribe_missing=True, generate_metadata=False
    )
    seen: List[Any] = []

    def transcribe(job: Any, *a: Any, **k: Any) -> Any:
        seen.append(job.feed_authors)
        return True, "t.txt", 0

    monkeypatch.setattr(transcription, "_authorise_transcription_spend", lambda job, cfg: True)
    monkeypatch.setattr(transcription, "_hosts_for_episode", lambda result, job: set())
    monkeypatch.setattr(transcription, "transcribe_media_to_text", transcribe)
    done = Mock()
    done.is_set.return_value = True
    episodes: Any = [SimpleNamespace(idx=1)]
    transcription.process_transcription_jobs_concurrent(
        transcription_resources=resources,
        download_args=[],
        episodes=episodes,
        feed=_feed(AUTHORS),
        cfg=cfg,
        effective_output_dir="out",
        run_suffix=None,
        feed_metadata=Mock(),
        host_detection_result=Mock(),
        processing_resources=ProcessingResources(
            processing_jobs=[], processing_jobs_lock=None, processing_complete_event=None
        ),
        pipeline_metrics=metrics.Metrics(),
        summary_provider=None,
        downloads_complete_event=done,
        saved_counter=[0],
    )
    assert seen == [AUTHORS]


class _Stop(Exception):
    pass


def test_the_orchestrator_hands_the_feeds_authors_to_the_download_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from podcast_scraper.workflow import orchestration

    got: Dict[str, Any] = {}

    def prepare(*a: Any, **k: Any) -> Any:
        got.update(k)
        raise _Stop

    monkeypatch.setattr(
        orchestration.wf_stages.processing, "prepare_episode_download_args", prepare
    )
    none: Any = None
    with pytest.raises(_Stop):
        orchestration._process_episodes_with_threading(
            none,
            [],
            _feed(AUTHORS),
            "out",
            None,
            none,
            none,
            none,
            none,
            metrics.Metrics(),
            None,
            None,
            0.0,
        )
    assert got.get("feed_authors") == AUTHORS


def test_the_download_args_carry_the_feeds_authors(tmp_path) -> None:
    from podcast_scraper.workflow.stages import processing
    from podcast_scraper.workflow.types import HostDetectionResult, TranscriptionResources

    cfg = config_module.Config(
        rss="https://feed.example/rss",
        output_dir=str(tmp_path),
        generate_metadata=True,
        generate_summaries=False,
        transcribe_missing=False,
        auto_speakers=False,
    )
    tres = TranscriptionResources(
        transcription_provider=None,
        temp_dir=str(tmp_path),
        transcription_jobs=queue.Queue(),
        transcription_jobs_lock=None,
        saved_counter_lock=None,
    )
    args = processing.prepare_episode_download_args(
        [_episode()],
        cfg,
        str(tmp_path),
        None,
        tres,
        HostDetectionResult(set(), None, None),
        metrics.Metrics(),
        feed_authors=AUTHORS,
    )
    assert len(args) == 1
    assert args[0][10] == AUTHORS


def test_the_download_path_hands_the_feeds_authors_to_the_native_roster(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        epx, "_fetch_transcript_content", lambda url, cfg: (_NAMED.encode("utf-8"), "text/vtt")
    )
    got: Dict[str, Any] = {}

    def native_roster(result: Dict[str, Any], cfg: Any, **context: Any) -> Dict[str, Any]:
        got.update(context)
        return result

    monkeypatch.setattr(stage_hooks, "native_roster", native_roster)
    cfg = config_module.Config(output_dir=str(tmp_path))
    epx.process_transcript_download(
        _episode(),
        "http://feed.example/t.vtt",
        "text/vtt",
        cfg,
        str(tmp_path),
        None,
        detected_speaker_names=["Mark", "Anna"],
        metadata_named=[],
        feed_hosts=[],
        feed_authors=AUTHORS,
    )
    assert got.get("feed_authors") == AUTHORS


def test_the_next_published_transcript_also_gets_the_feeds_authors(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first transcript refused for carrying no turns, the next candidate is downloaded with
    the same roster inputs."""
    calls: List[Dict[str, Any]] = []

    def download(episode: Any, url: str, *a: Any, **k: Any) -> Any:
        calls.append(dict(k, url=url))
        if len(calls) == 1:
            return False, None, epx.TRANSCRIPT_LACKS_SPEAKERS, 0
        return True, "t.txt", "direct_download", 0

    monkeypatch.setattr(epx, "process_transcript_download", download)
    episode = _episode()
    episode.transcript_urls = [
        ("http://feed.example/a.vtt", "text/vtt"),
        ("http://feed.example/b.vtt", "text/vtt"),
    ]
    cfg = config_module.Config(output_dir=str(tmp_path))
    epx.process_episode_download(
        episode,
        cfg,
        str(tmp_path),
        str(tmp_path),
        None,
        queue.Queue(),
        None,
        ["Mark", "Anna"],
        [],
        [],
        AUTHORS,
    )
    assert len(calls) == 2
    assert calls[1].get("feed_authors") == AUTHORS


def test_the_episode_download_passes_the_feeds_authors_to_the_transcript_download(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got: Dict[str, Any] = {}

    def download(*a: Any, **k: Any) -> Any:
        got.update(k)
        return True, "t.txt", "direct_download", 0

    monkeypatch.setattr(epx, "process_transcript_download", download)
    cfg = config_module.Config(output_dir=str(tmp_path))
    epx.process_episode_download(
        _episode(),
        cfg,
        str(tmp_path),
        str(tmp_path),
        None,
        queue.Queue(),
        None,
        ["Mark", "Anna"],
        [],
        [],
        AUTHORS,
    )
    assert got.get("feed_authors") == AUTHORS
