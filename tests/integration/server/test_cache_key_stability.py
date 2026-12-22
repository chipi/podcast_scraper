"""Every cache a read fills is a hit when the same read runs again (database's stall plan,
2026-12-22, batch-4 test 2).

The player-api stall of 2026-12-22 was a cache whose key was new on every call: the news-subject
index keyed on ``id()`` of a list ``cached_served_items`` built afresh for each listener read, so
every read rebuilt it. Answers stayed right; only the cost was wrong, and no test looked at cost.

Two checks, each as the public and as the admin, on the served rows of the committed corpus:

- Every parameterless GET route of the API is read twice; after the first pass and its background
  rebuilds, the second pass misses no ``perf_cache`` namespace. A route whose outer cache hits never
  reaches the caches under it, so an unstable key below a stable one is not seen here.
- So the shared reads the Player builds on are also called directly, twice: the second call
  misses nothing and hands back the same object, which a caller may key a cache of its own on
  (the shape of the news-subject index's ``id()`` key).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterator, List

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.catalog_cache import cached_catalog  # noqa: E402
from tests._corpus_rows import corpus_rows_settled  # noqa: E402

pytestmark = [pytest.mark.integration]

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    # The first catalog read imports the fixture corpus into this worker's rows.
    assert cached_catalog(_FIXTURE, viewer=Viewer.ADMIN)
    perf_cache.clear()
    with corpus_rows_settled():
        yield
    perf_cache.clear()


def _client(posture: str | None) -> TestClient:
    app = create_app(_FIXTURE, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    return TestClient(app)


def _plain_get_paths(client: TestClient) -> List[str]:
    """Every GET route the API documents with no path parameter and no required parameter."""
    paths = []
    for path, methods in client.app.openapi()["paths"].items():
        get = methods.get("get")
        if get is None or "{" in path:
            continue
        if any(p.get("required") for p in get.get("parameters", [])):
            continue
        paths.append(path)
    return sorted(paths)


def _misses() -> dict[str, int]:
    return {ns: s["misses"] for ns, s in perf_cache.stats().items()}


@pytest.mark.parametrize("posture", [None, "full"], ids=["public", "admin"])
def test_a_second_read_of_every_route_misses_no_cache(rows: None, posture: str | None) -> None:
    client = _client(posture)
    paths = _plain_get_paths(client)
    assert len(paths) > 20, paths

    def read_all() -> list[str]:
        answered = []
        for path in paths:
            if client.get(path).status_code == 200:
                answered.append(path)
        return answered

    first = read_all()
    assert perf_cache.wait_for_rebuilds()
    before = _misses()
    second = read_all()
    assert perf_cache.wait_for_rebuilds()
    after = _misses()
    assert len(first) > 20, first
    missed = {ns: after[ns] - before.get(ns, 0) for ns in after if after[ns] != before.get(ns, 0)}
    assert missed == {}, f"missed on a repeated read of {len(second)} routes: {missed}"


def _shared_readers(viewer: Viewer) -> dict[str, Callable[[], Any]]:
    """The cached reads the Player's routes build on (its rails, news, search and graph), each
    documented as handing back the cached value itself: a caller may key a cache of its own on
    it, so a second read must return the same object, not an equal copy."""
    from podcast_scraper.search.corpus_search import _speaker_id_map
    from podcast_scraper.search.episode_gi import rows_episode_gi
    from podcast_scraper.search.groupings_served import storyline_map_by_topic, theme_map_by_topic
    from podcast_scraper.server.kg_index import get_kg_index
    from podcast_scraper.server.news_access import cached_served_items

    return {
        "get_kg_index": lambda: get_kg_index(_FIXTURE, viewer=viewer),
        "rows_episode_gi": lambda: rows_episode_gi(viewer=viewer),
        "cached_served_items": lambda: cached_served_items(_FIXTURE, viewer=viewer),
        "theme_map_by_topic": lambda: theme_map_by_topic(_FIXTURE),
        "storyline_map_by_topic": lambda: storyline_map_by_topic(_FIXTURE),
        "speaker_id_map": lambda: _speaker_id_map(_FIXTURE),
    }


@pytest.mark.parametrize("viewer", [Viewer.PUBLIC, Viewer.ADMIN], ids=lambda v: v.value)
def test_a_shared_cached_read_returns_the_same_object_and_misses_nothing(
    rows: None, viewer: Viewer
) -> None:
    readers = _shared_readers(viewer)
    first = {name: read() for name, read in readers.items()}
    assert perf_cache.wait_for_rebuilds()
    before = _misses()
    second = {name: read() for name, read in readers.items()}
    after = _misses()
    new_objects = [name for name in readers if second[name] is not first[name]]
    missed = {ns: after[ns] - before.get(ns, 0) for ns in after if after[ns] != before.get(ns, 0)}
    assert (new_objects, missed) == ([], {})
