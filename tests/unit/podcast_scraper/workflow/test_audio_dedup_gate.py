# mypy: disable-error-code="call-arg"
# Deliberate: Config(rss_url=...) — the field declares alias="rss"; populate-by-name accepts
# either at runtime (same pragma as test_uninitialized_provider_never_fakes_a_result.py).
"""The content-duplicate gate: a republished episode must not bill ASR twice (#1656).

``skip_existing`` is GUID-keyed, so a feed republishing the same content under a new GUID used
to schedule a second full transcription. The gate fingerprints the downloaded bytes and refuses
to schedule ASR for content the corpus already transcribed — across runs (persistent index) and
within one run (in-process pending claim). Acceptance from the issue: detected BEFORE
transcription is billed, by a fingerprint, not a title heuristic.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

import pytest

from podcast_scraper import config
from podcast_scraper.db import audio_fingerprints as fingerprint_rows
from podcast_scraper.models import Episode
from podcast_scraper.utils import audio_fingerprint
from podcast_scraper.workflow import episode_processor
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("over_rows")]


# Above MIN_FINGERPRINT_BYTES (256 KiB) — content identity only applies to plausible episodes.
AUDIO_BYTES = b"identical enclosure bytes, byte for byte" * 8192


def _episode(idx: int, guid: str, title: str, media_url: str) -> Episode:
    item = ET.Element("item")
    guid_el = ET.SubElement(item, "guid")
    guid_el.text = guid
    return Episode(
        idx=idx,
        title=title,
        title_safe=f"ep-{idx}",
        item=item,
        transcript_urls=[],
        media_url=media_url,
        media_type="audio/mpeg",
    )


@pytest.fixture()
def corpus(tmp_path: Path, monkeypatch) -> Iterator[Path]:
    audio_fingerprint.reset_pending_for_tests()
    fingerprint_rows._HELD.clear()

    def _fake_download(episode, cfg, temp_media, pipeline_metrics, effective_output_dir):
        Path(temp_media).write_bytes(AUDIO_BYTES)
        return True, len(AUDIO_BYTES), 0.01

    monkeypatch.setattr(episode_processor, "_download_or_reuse_media", _fake_download)
    (tmp_path / "tmp").mkdir()
    yield tmp_path
    fingerprint_rows._HELD.clear()


def _cfg(tmp_path: Path, **overrides) -> config.Config:
    return config.Config(
        rss_url="https://example.com/feed.xml",
        output_dir=str(tmp_path),
        **overrides,
    )


def _schedule(cfg: config.Config, tmp_path: Path, episode: Episode):
    return episode_processor.download_media_for_transcription(
        episode,
        cfg,
        temp_dir=str(tmp_path / "tmp"),
        effective_output_dir=str(tmp_path),
        run_suffix=None,
    )


def test_same_run_republish_with_new_guid_never_reaches_asr(corpus: Path):
    """Two identical enclosures in one work queue: the second must not get a job."""
    cfg = _cfg(corpus)
    first = _schedule(cfg, corpus, _episode(1, "guid-original", "The Episode", "https://cdn/a.mp3"))
    assert first is not None, "the first copy is new content and must transcribe"

    second = _schedule(
        cfg, corpus, _episode(2, "guid-republish", "The Episode (rerun)", "https://cdn/b.mp3")
    )
    assert second is None, (
        "identical bytes under a new GUID were scheduled for transcription — "
        "the republish would be billed to ASR a second time (#1656)"
    )


def test_cross_run_republish_is_caught_by_the_persistent_index(corpus: Path):
    """A republish months later (fresh process): the recorded fingerprint must catch it."""
    cfg = _cfg(corpus)
    first = _schedule(cfg, corpus, _episode(1, "guid-original", "The Episode", "https://cdn/a.mp3"))
    assert first is not None
    # The first copy's transcript was saved; the pipeline records its fingerprint.
    episode_processor._register_audio_fingerprint(first, cfg, str(corpus), "transcripts/0001.txt")
    # Fresh process: the in-memory pending set is gone, only the on-disk index remains.
    audio_fingerprint.reset_pending_for_tests()

    second = _schedule(
        cfg, corpus, _episode(7, "guid-bestof", "Best of: The Episode", "https://cdn/z.mp3")
    )
    assert second is None, "the persistent fingerprint index missed a cross-run republish"


def test_a_retry_of_the_same_episode_is_not_a_duplicate(corpus: Path):
    """Same GUID re-encountering its own bytes is a retry and must proceed to ASR."""
    cfg = _cfg(corpus)
    assert _schedule(cfg, corpus, _episode(1, "guid-x", "Ep", "https://cdn/a.mp3")) is not None
    retry = _schedule(cfg, corpus, _episode(1, "guid-x", "Ep", "https://cdn/a.mp3"))
    assert retry is not None, "an episode was treated as a duplicate of itself"


def test_tiny_identical_files_are_never_treated_as_duplicates(corpus: Path, monkeypatch):
    """Identical bytes below the size floor are a shared FAILURE artifact, not shared content.

    Two truncated downloads or CDN error pages hash identically; dup-skipping on them would mark
    a real episode as already-transcribed because another episode's download failed the same way
    (#1834 is this exact artifact class). Below MIN_FINGERPRINT_BYTES the gate must stand down.
    """
    tiny = b"\xff\xfb\x90\x00" * 32

    def _tiny_download(episode, cfg, temp_media, pipeline_metrics, effective_output_dir):
        Path(temp_media).write_bytes(tiny)
        return True, len(tiny), 0.01

    monkeypatch.setattr(episode_processor, "_download_or_reuse_media", _tiny_download)
    cfg = _cfg(corpus)
    first = _schedule(cfg, corpus, _episode(1, "guid-a", "Ep", "https://cdn/a.mp3"))
    second = _schedule(cfg, corpus, _episode(2, "guid-b", "Ep 2", "https://cdn/b.mp3"))
    assert (
        first is not None and second is not None
    ), "identical sub-floor payloads were deduped — a failed download would eat a real episode"
    assert first.audio_sha256 is None, "sub-floor files must not be fingerprinted at all"


def test_the_gate_has_a_kill_switch(corpus: Path):
    """audio_dedup_enabled=False restores the old behaviour entirely."""
    cfg = _cfg(corpus, audio_dedup_enabled=False)
    assert _schedule(cfg, corpus, _episode(1, "guid-a", "Ep", "https://cdn/a.mp3")) is not None
    assert _schedule(cfg, corpus, _episode(2, "guid-b", "Ep 2", "https://cdn/b.mp3")) is not None


def _sync_feed(cfg: config.Config, directory: Path, guid: str) -> None:
    """The episode's rows, as its sync writes them: the fingerprint the gate held for the feed
    becomes a row, and a later copy's skip can be recorded against it."""
    import json

    from podcast_scraper.db.corpus_writer import sync_episode
    from podcast_scraper.workflow.metadata_generation import generate_feed_id

    doc = {
        "feed": {
            "feed_id": generate_feed_id(str(cfg.rss_url)),
            "title": "A show",
            "language": "en",
        },
        "episode": {
            "episode_id": f"episode:{guid}",
            "guid": guid,
            "title": "E",
            "language": "en",
            "published_date": "2026-11-20T08:00:00+00:00",
        },
    }
    meta = directory / f"{guid}.metadata.json"
    meta.write_text(json.dumps(doc), encoding="utf-8")
    transcript = directory / "transcript.txt"
    transcript.write_text("Hello.\n", encoding="utf-8")
    assert sync_episode(meta, transcript) == "written"


def _item(guid: str) -> ET.Element:
    it = ET.Element("item")
    ET.SubElement(it, "guid").text = guid
    return it


def test_a_skipped_republish_is_not_selected_again_next_night(corpus: Path):
    """Prod nightly 2026-11-25, Simplecast JT6pbPkg: the skip wrote no metadata.

    ``episode_selection=unprocessed`` reads ``run_*/metadata/*.metadata.json`` for what is
    already done, and a content-duplicate skip writes none, so the republish was a candidate
    again every night: one of the feed's slots, a full download and the same skip, forever.
    """
    from podcast_scraper.workflow.stages import scraping

    cfg = _cfg(corpus, episode_selection="unprocessed")
    first = _schedule(cfg, corpus, _episode(1, "guid-original", "The Episode", "https://cdn/a.mp3"))
    assert first is not None
    episode_processor._register_audio_fingerprint(first, cfg, str(corpus), "transcripts/0001.txt")
    _sync_feed(cfg, corpus, "guid-original")
    audio_fingerprint.reset_pending_for_tests()
    assert (
        _schedule(cfg, corpus, _episode(2, "guid-republish", "Rerun", "https://cdn/b.mp3")) is None
    )

    kept = scraping._drop_already_ingested([_item("guid-republish"), _item("guid-new")], cfg)

    assert [scraping.extract_item_guid(i) for i in kept] == ["guid-new"]


def test_a_same_run_twin_skip_is_not_remembered(corpus: Path):
    """An in-flight claim can still fail; the twin must stay a candidate for the next run."""
    cfg = _cfg(corpus)
    assert _schedule(cfg, corpus, _episode(1, "guid-a", "Ep", "https://cdn/a.mp3")) is not None
    assert _schedule(cfg, corpus, _episode(2, "guid-b", "Ep 2", "https://cdn/b.mp3")) is None

    assert audio_fingerprint.known_duplicate_identities(str(corpus), feed_url=cfg.rss_url) == set()


def test_re_recording_the_original_keeps_its_duplicates(corpus: Path):
    """A retry of the original re-records its digest; the skipped republish must stay known."""
    cfg = _cfg(corpus)
    first = _schedule(cfg, corpus, _episode(1, "guid-a", "Ep", "https://cdn/a.mp3"))
    assert first is not None
    episode_processor._register_audio_fingerprint(first, cfg, str(corpus), "transcripts/0001.txt")
    _sync_feed(cfg, corpus, "guid-a")
    audio_fingerprint.reset_pending_for_tests()
    assert _schedule(cfg, corpus, _episode(2, "guid-b", "Ep 2", "https://cdn/b.mp3")) is None

    episode_processor._register_audio_fingerprint(first, cfg, str(corpus), "transcripts/0001.txt")

    known = audio_fingerprint.known_duplicate_identities(str(corpus), feed_url=cfg.rss_url)
    assert known == {"guid-b"}
