"""The api's per-request filesystem work stays out: a corpus root is resolved once per process,
and the news token's folder glob is held as the catalog token is (Player's sampler, 2026-12-18:
``realpath``, ``glob`` and ``stat`` re-derived per request were ~26% of the api's CPU under 32
clients). A candidate path under a root is still resolved on every call: that is the check."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.server import catalog_cache, news_access
from podcast_scraper.utils import path_validation

pytestmark = [pytest.mark.unit]


@pytest.fixture
def realpaths(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    seen: list[str] = []
    real = os.path.realpath

    def counting(p: Any, *a: Any, **kw: Any) -> str:
        seen.append(os.fspath(p))
        return str(real(p, *a, **kw))

    _realpath_once = getattr(path_validation, "_realpath_once", None)
    if _realpath_once is not None:
        _realpath_once.cache_clear()
    monkeypatch.setattr(path_validation.os.path, "realpath", counting)
    yield seen
    if _realpath_once is not None:
        _realpath_once.cache_clear()


@pytest.fixture
def globs(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    seen: list[str] = []
    real = Path.glob

    def counting(self: Path, pattern: str, *a: Any, **kw: Any) -> Any:
        seen.append(pattern)
        return real(self, pattern, *a, **kw)

    holds: dict = getattr(news_access, "_HOLDS", {})
    holds.clear()
    monkeypatch.setattr(Path, "glob", counting)
    yield seen
    holds.clear()


def _news_corpus(tmp_path: Path) -> Path:
    (tmp_path / "sources" / "news_article" / "feed-a" / "run-1" / "metadata").mkdir(parents=True)
    return tmp_path


def test_a_corpus_root_is_resolved_once_per_process(tmp_path: Path, realpaths: list[str]) -> None:
    # ``catalog_cache._key`` is ``resolved_root``; the test harness wraps ``_key``
    # (tests/_corpus_rows.py).
    for _ in range(5):
        path_validation.resolved_root(tmp_path)
        path_validation.safe_relpath_under_corpus_root(tmp_path, "metadata/a.json")
        path_validation.safe_fixed_file_under_root(tmp_path, "corpus_manifest.json")
    assert realpaths == [str(tmp_path)]


def test_a_relative_root_is_resolved_on_every_call(realpaths: list[str]) -> None:
    for _ in range(3):
        path_validation.resolved_root("corpus")
    assert realpaths == ["corpus", "corpus", "corpus"]


def test_a_candidate_under_the_root_is_resolved_on_every_call(
    tmp_path: Path, realpaths: list[str]
) -> None:
    candidate = tmp_path / "a.json"
    for _ in range(3):
        assert path_validation.resolves_under_root(candidate, tmp_path)
    assert realpaths.count(str(candidate)) == 3
    assert realpaths.count(str(tmp_path)) == 1


def test_a_symlink_out_of_the_root_is_still_refused(tmp_path: Path, realpaths: list[str]) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (root / "escape.json").symlink_to(outside)
    assert path_validation.resolves_under_root(root / "escape.json", root) is False


def test_the_news_token_globs_once_per_request(
    tmp_path: Path, globs: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    root = _news_corpus(tmp_path)
    for _ in range(2):
        with catalog_cache.request_scope():
            tokens = {news_access._token(root) for _ in range(5)}
        assert len(tokens) == 1
    assert globs == ["*/*/metadata", "*/*/metadata"]


def test_outside_a_request_the_news_token_is_read_on_every_call(
    tmp_path: Path, globs: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No hold across requests (database, 2026-12-18): a rights change is served from the next
    request, so a call outside any request (a job, a CLI) holds nothing either."""
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    root = _news_corpus(tmp_path)
    news_access._token(root)
    news_access._token(root)
    assert globs == ["*/*/metadata", "*/*/metadata"]


def test_served_from_rows_the_rows_token_is_read_once_per_request(
    tmp_path: Path, globs: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    reads: list[Path] = []

    def _rows_token(root: Path) -> float:
        reads.append(root)
        return 1.0

    monkeypatch.setattr(news_access, "_rows_token", _rows_token)
    with catalog_cache.request_scope():
        for _ in range(5):
            news_access._token(tmp_path)
    assert reads == [tmp_path]


def test_a_fresh_block_reads_the_news_token_again(
    tmp_path: Path, globs: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    root = _news_corpus(tmp_path)
    news_access._token(root)
    with perf_cache.fresh():
        news_access._token(root)
        news_access._token(root)
    assert globs == ["*/*/metadata", "*/*/metadata"]


def test_past_the_hold_the_news_token_is_read_again(
    tmp_path: Path, globs: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    monkeypatch.setattr(catalog_cache, "TOKEN_HOLD_S", 0.0)
    root = _news_corpus(tmp_path)
    news_access._token(root)
    news_access._token(root)
    assert globs == ["*/*/metadata", "*/*/metadata"]
