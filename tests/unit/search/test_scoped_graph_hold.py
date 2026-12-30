"""A scoped request never waits on a refresh of the corpus-wide facts once some exist.

``scoped_graph.host_facts`` holds the last facts per corpus token (``perf_cache``, ``stale_ok``):
only the first build is waited for. A later token serves the held facts while one background
builder builds the new ones, and a request during that build starts no second one."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Iterator, List

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.search import scoped_graph
from podcast_scraper.search.scoped_graph import HostFacts

pytestmark = pytest.mark.unit


def _facts(name: str) -> HostFacts:
    return HostFacts(
        roles={f"person:{name}": "host"}, demoted=frozenset(), merges={}, names={}, notes={}
    )


@pytest.fixture
def token(monkeypatch: pytest.MonkeyPatch) -> Iterator[List[float]]:
    perf_cache.clear()
    now = [1.0]
    monkeypatch.setattr(perf_cache, "corpus_mtime", lambda root: now[0])
    # The audience rule on a stale serve is perf_cache's own (test_perf_cache); here only the
    # single-flight and the held facts are under test.
    monkeypatch.setattr(perf_cache, "_hidden_now", lambda: frozenset())
    perf_cache.note_hidden(1.0, frozenset())
    yield now
    perf_cache.wait_for_rebuilds(5)
    perf_cache.clear()


def _wait_until(predicate: Any) -> None:
    deadline = time.time() + 5
    while not predicate():
        assert time.time() < deadline, "timed out"
        time.sleep(0.01)


def test_a_new_corpus_token_serves_the_held_facts_while_one_builder_builds(
    tmp_path: Path, token: List[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    builds: List[str] = []
    started, release = threading.Event(), threading.Event()

    def build(root: Path, *_viewer: object) -> HostFacts:
        if builds:
            started.set()
            assert release.wait(5)
        builds.append(str(root))
        return _facts(f"v{len(builds)}")

    monkeypatch.setattr(scoped_graph, "_build_host_facts", build)
    assert scoped_graph.host_facts(tmp_path) == _facts("v1")

    token[0] = 2.0
    begun = time.monotonic()
    assert scoped_graph.host_facts(tmp_path) == _facts("v1")
    assert started.wait(5)
    assert scoped_graph.host_facts(tmp_path) == _facts("v1")
    assert time.monotonic() - begun < 1.0

    release.set()
    _wait_until(lambda: perf_cache.cache_peek(scoped_graph._FACTS_NS, str(tmp_path.resolve()), 2.0))
    assert scoped_graph.host_facts(tmp_path) == _facts("v2")
    assert len(builds) == 2
