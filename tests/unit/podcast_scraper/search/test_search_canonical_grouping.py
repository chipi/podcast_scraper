"""Search groups insight hits by canonical insight (plan row 27): the best-ranked member stays,
carrying the canonical's id and counts; a lifted insight carries them too."""

from __future__ import annotations

from typing import Any, Dict, List

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search.corpus_search import _group_by_canonical

C1 = "019ad2c4-7f1e-7c3a-9b2e-5d4f6a8b0c11"
C2 = "019ad2c4-7f1e-7c3a-9b2e-5d4f6a8b0c22"
FOUND = {
    "insight:a": {"canonical_id": C1, "other_episode_count": 3, "show_count": 2},
    "insight:b": {"canonical_id": C1, "other_episode_count": 3, "show_count": 2},
    "insight:c": {"canonical_id": C2, "other_episode_count": 1, "show_count": 1},
}


def _insight(natural_id: str) -> Dict[str, Any]:
    return {
        "doc_id": f"idx:{natural_id}",
        "metadata": {"doc_type": "insight", "source_id": natural_id},
    }


def _transcript(lifted: str | None = None) -> Dict[str, Any]:
    row: Dict[str, Any] = {"doc_id": "chunk:1", "metadata": {"doc_type": "transcript"}}
    if lifted is not None:
        row["lifted"] = {"insight": {"id": lifted, "text": "x"}}
    return row


def test_the_best_ranked_member_of_a_canonical_stays_with_its_counts() -> None:
    asked: List[List[str]] = []

    def fetch(ids: List[str]) -> Dict[str, Dict[str, Any]]:
        asked.append(ids)
        return {k: v for k, v in FOUND.items() if k in ids}

    rows = [
        _insight("insight:b"),
        _transcript("insight:c"),
        _insight("insight:a"),
        _insight("insight:solo"),
        _insight("insight:c"),
    ]
    out = _group_by_canonical(rows, set(), fetch, viewer=Viewer.ADMIN)
    assert asked == [["insight:b", "insight:a", "insight:solo", "insight:c"]]
    assert [r["metadata"].get("source_id") for r in out] == [
        "insight:b",
        None,
        "insight:solo",
        "insight:c",
    ]
    assert out[0]["metadata"]["canonical_id"] == C1
    assert out[0]["metadata"]["other_episode_count"] == 3
    assert out[2]["metadata"] | {} == {
        "doc_type": "insight",
        "source_id": "insight:solo",
        "canonical_id": None,
        "other_episode_count": 0,
        "show_count": 0,
    }
    assert out[1]["lifted"]["insight"]["canonical_id"] == C2


def test_a_canonical_seen_earlier_on_the_page_drops_its_later_members() -> None:
    seen = {C1}
    out = _group_by_canonical([_insight("insight:a")], seen, lambda ids: FOUND, viewer=Viewer.ADMIN)
    assert out == []


def test_a_page_with_no_insight_asks_nothing() -> None:
    def refuse(_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        raise AssertionError("asked with no insight on the page")

    rows = [_transcript()]
    assert _group_by_canonical(rows, set(), refuse, viewer=Viewer.ADMIN) == rows
