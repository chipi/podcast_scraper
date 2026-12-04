"""The index coverage counter (scripts/tools/count_indexed_episodes.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts.tools import count_indexed_episodes

pytestmark = [pytest.mark.unit]


def _corpus(root: Path, *, indexed: list[str]) -> Path:
    for n in (1, 2):
        meta = root / "feeds" / "p01" / "metadata" / f"000{n}.metadata.json"
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(json.dumps({"episode": {"episode_id": f"ep-{n}"}}), encoding="utf-8")
    news = root / "sources" / "news_article" / "daily" / "metadata" / "a.metadata.json"
    news.parent.mkdir(parents=True, exist_ok=True)
    news.write_text(json.dumps({"content_type": "news_article", "item_id": "n"}), encoding="utf-8")
    (root / "search").mkdir()
    docs: dict[str, dict] = {f"chunk:p01__{e}:0": {} for e in indexed}
    (root / "search" / "metadata.json").write_text(json.dumps(docs), encoding="utf-8")
    return root


def _run(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(sys, "argv", ["count_indexed_episodes.py", str(corpus)])
    return count_indexed_episodes.main()


def test_news_articles_are_not_counted_as_episodes_the_index_must_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The news build records nothing in search/metadata.json, so a covered corpus with news
    reported a MISMATCH (the app corpus: 55 of 62, the 7 news articles)."""
    assert _run(_corpus(tmp_path, indexed=["ep-1", "ep-2"]), monkeypatch) == 0
    assert "across 2 episode(s); 2 podcast episode(s) on disk" in capsys.readouterr().out


def test_a_podcast_episode_missing_from_the_index_is_still_a_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(_corpus(tmp_path, indexed=["ep-1"]), monkeypatch) == 1
    assert "MISMATCH" in capsys.readouterr().out
