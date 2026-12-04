"""The episode readers' rows path and millisecond rounding, against the mutants review of #2716
found surviving: half-up milliseconds, the ad-free start match to 2 decimals, an episode whose rows
hold only the ad-free transcript, and the stored label guard of ``turn_text``."""

from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db import engines, intents, transcript_segments
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.document_cut import turn_text
from podcast_scraper.server import app_episode_search as search
from podcast_scraper.server.corpus_catalog import CatalogEpisodeRow


def _row() -> CatalogEpisodeRow:
    row = CatalogEpisodeRow(
        metadata_relative_path="feeds/f/run/metadata/e1.metadata.json",
        feed_id="f",
        feed_title="F",
        episode_id="e1",
        episode_title="Episode one",
        publish_date="2026-11-01",
        summary_title=None,
        summary_bullets=(),
        summary_text=None,
        gi_relative_path="",
        kg_relative_path="",
        bridge_relative_path="",
        has_gi=False,
        has_kg=False,
        has_bridge=False,
    )
    return dataclasses.replace(row, item_id=7)


def test_seconds_become_milliseconds_half_up_not_truncated() -> None:
    # 1.948 * 1000 is 1947.9999...: truncated it was 1947, one under the stored 1948.
    assert search._ms(1.948) == 1948
    assert (search._ms(1.0005), search._ms(1.0004), search._ms(None)) == (1001, 1000, 0)


def test_a_raw_start_the_ad_free_file_kept_is_matched_to_two_decimals() -> None:
    raw = [
        {"start": 1.004, "end": 2.0, "text": "kept: 1.00 after rounding"},
        {"start": 1.006, "end": 3.0, "text": "cut: 1.01 is not an ad-free start"},
    ]
    assert search.ad_spans_from_segments(raw, [{"start": 1.0, "end": 2.0}]) == [(1006, 3000)]


def test_rows_with_only_the_ad_free_transcript_serve_it_and_find_no_ads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [
        {"start": 0.0, "end": 1.5, "text": "Hello."},
        {"start": 1.5, "end": 3.0, "text": "Goodbye."},
    ]
    asked: List[str] = []

    def raw_segments(_conn: Any, item_id: int, variant: str) -> Optional[List[Dict[str, Any]]]:
        assert item_id == 7
        asked.append(variant)
        return entries if variant == "adfree" else None

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(transcript_segments, "raw_segments", raw_segments)
    monkeypatch.setattr(
        intents,
        "served_variant",
        lambda _c, _i, purpose: "adfree" if purpose == "reading" else None,
    )
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", lambda _engine: contextlib.nullcontext())
    monkeypatch.setattr(perf_cache, "corpus_mtime", lambda _root: 0.0)
    for namespace in ("app_episode_segments", "app_episode_ad_spans"):
        perf_cache.clear(namespace)
    row = _row()
    segments = search.episode_segments(tmp_path, row)
    assert segments is not None and [s[:2] for s in segments] == [(0, 1500), (1500, 3000)]
    assert search.episode_ad_spans(tmp_path, row) == []
    timeline = search.episode_timeline(tmp_path, row)
    assert timeline[0] == segments and timeline[1] == []
    assert sorted(set(asked)) == ["adfree"]
    for namespace in ("app_episode_segments", "app_episode_ad_spans"):
        perf_cache.clear(namespace)


def test_a_bare_speaker_label_stays_when_the_stored_label_is_a_name() -> None:
    assert turn_text("SPEAKER: x", "Maya") == "SPEAKER: x"
    assert turn_text("Maya: x", "Maya") == "x"
