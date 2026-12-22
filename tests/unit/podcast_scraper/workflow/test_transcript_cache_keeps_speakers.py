"""A cached transcript is only replayed to a run whose speaker stage would have produced it (#2775).

The cache is checked before ASR and returns before the speaker stage, so a hit skips diarization.
Its key was audio, provider, model and preprocessing: nothing said whether the stored result had
speakers. Batch 3 item 10 (2026-12-10): run 1 transcribed a Spanish show with Public alone (no
speaker stage), run 2 with Common loaded hit that entry, got no speakers, and translation skipped
the episode as ``not_a_diarized_screenplay``; summary, GI and KG never ran."""

from __future__ import annotations

from typing import Any, Dict
from unittest.mock import Mock, patch

import pytest

from podcast_scraper import builtin_stage_hooks, config
from podcast_scraper.extensions import use_extensions
from podcast_scraper.stage_hooks import PipelineHooks
from podcast_scraper.workflow import episode_processor as epx

pytestmark = pytest.mark.unit


def _cfg(tmp_path, **overrides: Any) -> config.Config:
    base: Dict[str, Any] = {
        "rss_url": "https://example.com/feed.xml",
        "transcript_cache_enabled": True,
        "transcript_cache_dir": str(tmp_path / "cache"),
        "preprocessing_enabled": False,
    }
    base.update(overrides)
    return config.Config(**base)


def _speaker_stage(present: bool):
    hooks = PipelineHooks(name="b")
    if present:
        hooks = PipelineHooks(name="b", speakers_after_asr=lambda result, *a: (result, 0, 0, None))
    return patch.object(builtin_stage_hooks, "BUILTIN", hooks)


@pytest.fixture
def media(tmp_path):
    path = tmp_path / "episode.mp3"
    path.write_bytes(b"the same audio bytes in both runs")
    return str(path)


@pytest.fixture
def provider():
    p = Mock()
    p.name = "tailnet_dgx_whisper"
    with patch.object(epx, "_get_provider_model_name", return_value="turbo"):
        yield p


def _job(media: str):
    return epx.TranscriptionJob(
        idx=1, ep_title="Ports", ep_title_safe="Ports", temp_media=media, episode=None
    )


def _save(cfg, media, provider, **kw: Any) -> None:
    epx._save_transcript_to_cache_if_needed(
        _job(media),
        cfg,
        media,
        "Plain text with no speakers.",
        provider,
        segments=[{"start": 0.0, "end": 1.0, "text": "Plain text with no speakers."}],
        media_for_transcription=media,
        **kw,
    )


def _lookup(cfg, media, provider, tmp_path):
    with patch.object(epx, "_save_transcript_file", return_value="transcripts/0001 - Ports.txt"):
        return epx._check_transcript_cache(
            _job(media), cfg, media, None, str(tmp_path), None, transcription_provider=provider
        )


def test_an_entry_from_a_run_without_a_speaker_stage_is_a_miss_for_one_with_it(
    tmp_path, media, provider
) -> None:
    cfg = _cfg(tmp_path)
    with use_extensions([]), _speaker_stage(False):
        _save(cfg, media, provider)
    with use_extensions([]), _speaker_stage(True):
        assert (
            _lookup(cfg, media, provider, tmp_path) is None
        ), "a run that diarizes must transcribe again, not replay a transcript with no speakers"


def test_an_entry_from_a_run_with_diarization_off_is_a_miss_for_one_with_it_on(
    tmp_path, media, provider
) -> None:
    with use_extensions([]), _speaker_stage(True):
        _save(_cfg(tmp_path, diarize=False), media, provider)
        assert _lookup(_cfg(tmp_path, diarize=True), media, provider, tmp_path) is None


def test_the_same_speaker_stage_still_hits(tmp_path, media, provider) -> None:
    cfg = _cfg(tmp_path)
    with use_extensions([]), _speaker_stage(True):
        _save(cfg, media, provider)
        assert _lookup(cfg, media, provider, tmp_path) is not None


def test_a_transcript_whose_diarization_failed_is_not_cached(tmp_path, media, provider) -> None:
    cfg = _cfg(tmp_path)
    with use_extensions([]), _speaker_stage(True):
        _save(cfg, media, provider, diarization_error="RuntimeError")
        assert _lookup(cfg, media, provider, tmp_path) is None


def test_a_legacy_bare_hash_entry_is_not_served_to_a_request_naming_speakers(tmp_path) -> None:
    import json

    from podcast_scraper.cache import transcript_cache

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "abc.json").write_text(
        json.dumps({"transcript": "old", "provider": "tailnet_dgx_whisper", "model": "turbo"})
    )
    ask = dict(provider_name="tailnet_dgx_whisper", model="turbo")
    assert transcript_cache.get_cached_transcript_entry("abc", str(cache_dir), **ask) is not None
    assert (
        transcript_cache.get_cached_transcript_entry(
            "abc", str(cache_dir), speakers="dz=tailnet_dgx", **ask
        )
        is None
    )
