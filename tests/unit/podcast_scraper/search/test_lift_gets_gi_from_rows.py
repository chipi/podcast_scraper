"""The search path hands the transcript lift each episode's GI view only when it is served from
rows; in file mode the lift reads the GI files itself (``gi_for`` stays None)."""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper import perf_cache, read_hooks
from podcast_scraper.search import corpus_search
from podcast_scraper.search.episode_gi import episode_gi, RowsEpisodeGi

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _fresh_cache():
    perf_cache.clear()
    yield
    perf_cache.clear()


def _lift_kwargs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gi_cache) -> dict:
    seen: dict = {}

    def capture(enriched, output_dir, gi_paths, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(read_hooks, "lift_transcript_hits", capture)
    enrich = getattr(
        corpus_search._enrich_lift_and_slice, "__wrapped__", corpus_search._enrich_lift_and_slice
    )
    enrich([], tmp_path, gi_cache, {}, top_k=5, dedupe_kg_surfaces=True)
    return seen


def test_rows_pass_gi_for_over_the_episode_gi_map(monkeypatch, tmp_path) -> None:
    rows = RowsEpisodeGi({}, {})
    seen = _lift_kwargs(monkeypatch, tmp_path, rows)
    gi_for = seen["gi_for"]
    assert gi_for is not None
    assert gi_for("no-such-episode") is episode_gi(rows, "no-such-episode") is None


def test_file_mode_passes_no_gi_for(monkeypatch, tmp_path) -> None:
    seen = _lift_kwargs(monkeypatch, tmp_path, {"ep1": tmp_path / "ep1.gi.json"})
    assert seen["gi_for"] is None
