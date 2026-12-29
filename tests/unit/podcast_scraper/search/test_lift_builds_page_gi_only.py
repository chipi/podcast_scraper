"""With the KG surface dedupe the whole candidate list is enriched (its winners' counts need every
duplicate), but the transcript lift is judged for the served page only: its visibility check
built each lifted hit's episode GI, and lifting the whole list built it for 47-67 hits to serve
10 (#2759's review, 2026-12-09). Since batch 3 item 22 it reads the lifted insights alone, still
for the page only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import corpus_search

N = 50
HITS: list[Any] = list(range(N))


class _Recorder(corpus_search._VisibleInsights):
    def __init__(self) -> None:
        super().__init__({})
        self.judged: list[Any] = []

    def answer(self, pairs: Any) -> None:
        self.judged.extend(episode for episode, _insight in pairs)

    def __contains__(self, pair: object) -> bool:
        return True


@pytest.fixture()
def lifted_everywhere(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    asked: list[list[str]] = []

    def enrich(h: int, *_a: Any, **_k: Any) -> dict:
        return {
            "doc_id": f"chunk-{h}",
            "text": f"hit {h}",
            "metadata": {"doc_type": "transcript", "episode_id": f"ep-{h}"},
        }

    def lifts(ids: list[str], **_k: Any) -> dict:
        asked.append(ids)
        return {i: {"insight": {"id": f"ins-{i}"}} for i in ids}

    monkeypatch.setattr(corpus_search, "_enrich_hit", enrich)
    monkeypatch.setattr(corpus_search, "_fill_from_catalog", lambda rows, *_a, **_k: rows)
    monkeypatch.setattr(corpus_search, "_canonical_rows", lambda _ids, **_k: {})
    monkeypatch.setattr(corpus_search, "_lift_rows", lifts)
    monkeypatch.setattr(corpus_search, "_hydrate_transcript_hits", lambda rows, **_k: rows)
    monkeypatch.setattr(corpus_search, "_hydrate_quote_hits", lambda rows, **_k: rows)
    monkeypatch.setattr(corpus_search, "_attach_topic_cluster_metadata", lambda rows, root: None)
    monkeypatch.setattr(corpus_search, "_attach_storyline_metadata", lambda rows, root: rows)
    monkeypatch.setattr(corpus_search, "dedupe_kg_surface_rows", lambda rows, **_k: rows)
    monkeypatch.setattr("podcast_scraper.identity.display.person_display", lambda root: None)
    return asked


def test_the_lift_builds_gi_for_the_served_pages_hits_only(
    lifted_everywhere: list[list[str]],
) -> None:
    visible = _Recorder()
    page, stats = corpus_search._enrich_lift_and_slice(
        HITS,
        Path("/c"),
        {},
        {},
        top_k=5,
        dedupe_kg_surfaces=True,
        visible=visible,
        viewer=Viewer.ADMIN,
    )
    assert [r["doc_id"] for r in page] == [f"chunk-{h}" for h in range(5)]
    assert sorted(visible.judged) == sorted(f"ep-{h}" for h in range(5))
    assert [len(ids) for ids in lifted_everywhere] == [5]
    assert all(r["lifted"]["insight"]["id"] == f"ins-{r['doc_id']}" for r in page)
    assert all("canonical_id" in r["lifted"]["insight"] for r in page)


def test_without_the_dedupe_the_page_is_lifted_as_before(
    lifted_everywhere: list[list[str]],
) -> None:
    visible = _Recorder()
    page, _stats = corpus_search._enrich_lift_and_slice(
        HITS,
        Path("/c"),
        {},
        {},
        top_k=5,
        dedupe_kg_surfaces=False,
        visible=visible,
        viewer=Viewer.ADMIN,
    )
    assert [r["doc_id"] for r in page] == [f"chunk-{h}" for h in range(5)]
    assert all("lifted" in r for r in page)
    assert len(visible.judged) <= 5
