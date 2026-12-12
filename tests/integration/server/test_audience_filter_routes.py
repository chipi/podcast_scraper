"""RFC-138 §6.1 (a)-(b) on the Workbench's lists and search: ``audience`` narrows the feed list,
the episode list and search to the shows in review or the published ones for an admin; it is
ignored for anyone else; an invalid value is a 422. Each feed, episode and search hit carries its
audience for an admin only.

The committed corpus with its biggest show in review, as the Player guard puts it
(``tests/integration/server/test_review_show_guard.py`` in Player).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterator, NamedTuple

import pytest
from sqlalchemy import create_engine, func, select, update

from podcast_scraper import perf_cache
from podcast_scraper.db.schema import content_items, corpus_revision, sources
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.catalog_cache import cached_catalog  # noqa: E402
from tests._corpus_rows import corpus_rows_settled  # noqa: E402
from tests._database import worker_database_url  # noqa: E402

pytestmark = [pytest.mark.integration]

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"


class Corpus(NamedTuple):
    root: Path
    review_feed: str
    review_episodes: frozenset[str]
    #: A word of a review episode's title, to search for.
    query: str


def _put_in_review(item_ids: list[int]) -> None:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            source_ids = {
                r.source_id
                for r in conn.execute(
                    select(content_items.c.source_id).where(content_items.c.item_id.in_(item_ids))
                )
            }
            conn.execute(
                update(sources).where(sources.c.source_id.in_(source_ids)).values(audience="review")
            )
            conn.execute(
                update(content_items)
                .where(content_items.c.source_id.in_(source_ids))
                .values(audience="review")
            )
            conn.execute(
                update(corpus_revision)
                .where(corpus_revision.c.id == 1)
                .values(revision=corpus_revision.c.revision + 1, updated_at=func.now())
            )
    finally:
        engine.dispose()
    perf_cache.clear()


@pytest.fixture
def corpus(monkeypatch: pytest.MonkeyPatch) -> Iterator[Corpus]:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    by_feed: dict[str, list] = defaultdict(list)
    for row in cached_catalog(_FIXTURE, viewer=Viewer.ADMIN):
        by_feed[row.feed_id].append(row)
    feed = sorted(by_feed, key=lambda f: (-len(by_feed[f]), f))[0]
    rows = by_feed[feed]
    _put_in_review([r.item_id for r in rows if r.item_id is not None])
    title = next(r.episode_title for r in rows if r.episode_title)
    with corpus_rows_settled():
        yield Corpus(_FIXTURE, feed, frozenset(r.episode_id for r in rows), title)


def _client(root: Path, posture: str | None) -> TestClient:
    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    return TestClient(app)


def _feeds(corpus: Corpus, posture: str | None = None, **params: str) -> list[dict]:
    r = _client(corpus.root, posture).get(
        "/api/corpus/feeds", params={"path": str(corpus.root), **params}
    )
    assert r.status_code == 200, r.text
    found: list[dict] = r.json()["feeds"]
    return found


def _episodes(corpus: Corpus, posture: str | None = None, **params: str) -> list[dict]:
    r = _client(corpus.root, posture).get(
        "/api/corpus/episodes", params={"path": str(corpus.root), "limit": "1000", **params}
    )
    assert r.status_code == 200, r.text
    found: list[dict] = r.json()["items"]
    return found


def test_the_feed_list_narrows_to_review_or_public_for_the_admin(corpus: Corpus) -> None:
    every = {f["feed_id"] for f in _feeds(corpus)}
    review = {f["feed_id"] for f in _feeds(corpus, audience="review")}
    public = {f["feed_id"] for f in _feeds(corpus, audience="public")}
    assert review == {corpus.review_feed}
    assert public == every - review and public


def test_each_feed_says_its_audience_to_the_admin(corpus: Corpus) -> None:
    said = {f["feed_id"]: f["audience"] for f in _feeds(corpus)}
    assert said[corpus.review_feed] == "review"
    assert {a for f, a in said.items() if f != corpus.review_feed} == {"public"}


def test_the_episode_list_narrows_to_review_or_public_for_the_admin(corpus: Corpus) -> None:
    review = _episodes(corpus, audience="review")
    public = _episodes(corpus, audience="public")
    assert {e["episode_id"] for e in review} == corpus.review_episodes
    assert {e["audience"] for e in review} == {"review"}
    assert public and {e["audience"] for e in public} == {"public"}
    assert len(review) + len(public) == len(_episodes(corpus))


@pytest.mark.parametrize("audience", ["all", "review", "public"])
def test_for_anyone_else_the_parameter_is_ignored_and_no_item_says_its_audience(
    corpus: Corpus, audience: str
) -> None:
    feeds = _feeds(corpus, "operator_public", audience=audience)
    episodes = _episodes(corpus, "operator_public", audience=audience)
    assert {f["feed_id"] for f in feeds} == {
        f["feed_id"] for f in _feeds(corpus, "operator_public")
    }
    assert corpus.review_feed not in {f["feed_id"] for f in feeds}
    assert len(episodes) == len(_episodes(corpus, "operator_public"))
    assert {f.get("audience") for f in feeds} | {e.get("audience") for e in episodes} == {None}


@pytest.mark.parametrize("route", ["/api/corpus/feeds", "/api/corpus/episodes", "/api/search"])
@pytest.mark.parametrize("posture", [None, "operator_public"])
def test_an_invalid_audience_is_a_422_for_everyone(
    corpus: Corpus, route: str, posture: str | None
) -> None:
    r = _client(corpus.root, posture).get(
        route, params={"path": str(corpus.root), "q": "x", "audience": "everyone"}
    )
    assert r.status_code == 422, r.text


def _search(corpus: Corpus, posture: str | None = None, **params: str) -> list[dict]:
    r = _client(corpus.root, posture).get(
        "/api/search",
        params={"path": str(corpus.root), "q": corpus.query, "top_k": "50", **params},
    )
    assert r.status_code == 200, r.text
    found: list[dict] = r.json()["results"]
    return found


def _episode_of(hit: dict) -> str | None:
    return (hit.get("metadata") or {}).get("episode_id")


def test_search_narrows_to_review_or_public_for_the_admin(
    app_validation_search_index: Path, corpus: Corpus
) -> None:
    review = _search(corpus, audience="review")
    public = _search(corpus, audience="public")
    assert review, "a search for a review episode's title found nothing in review"
    assert {_episode_of(h) for h in review} <= corpus.review_episodes
    assert not {_episode_of(h) for h in public} & corpus.review_episodes
    assert {h["metadata"]["audience"] for h in review} == {"review"}
    assert {h["metadata"].get("audience") for h in public if _episode_of(h)} == {"public"}


def test_search_for_anyone_else_ignores_the_parameter_and_says_no_audience(
    app_validation_search_index: Path, corpus: Corpus
) -> None:
    hits = _search(corpus, "operator_public", audience="review")
    assert [h["doc_id"] for h in hits] == [h["doc_id"] for h in _search(corpus, "operator_public")]
    assert not {_episode_of(h) for h in hits} & corpus.review_episodes
    assert {(h.get("metadata") or {}).get("audience") for h in hits} <= {None}


def test_an_admins_hits_say_their_audience_when_the_corpus_is_served_from_files(
    app_validation_search_index: Path, corpus: Corpus, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before the cut-over (and in Player's e2e run) the corpus is served from files: the hits are
    not hydrated from rows, and they still say their audience to the admin."""
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS)
    perf_cache.clear()
    review = _search(corpus, audience="review")
    assert review, "a search for a review episode's title found nothing in review"
    assert {h["metadata"].get("audience") for h in review if _episode_of(h)} == {"review"}


@pytest.mark.parametrize("served_from_rows", [True, False])
def test_no_hit_of_any_type_from_a_show_in_review_reaches_the_public(
    app_validation_search_index: Path,
    corpus: Corpus,
    monkeypatch: pytest.MonkeyPatch,
    served_from_rows: bool,
) -> None:
    """RFC-138: the index is built over every audience, so search drops a show in review's hits for
    a viewer who does not see review, whatever the hit's type and however the corpus is served.
    Served from files only transcript hits were dropped: a review episode's title, description and
    summary reached a listener (Player on MBP, batch-3/public 14bb34223)."""
    from podcast_scraper.search.capability import structured_corpus_search

    if not served_from_rows:
        monkeypatch.delenv(ENV_SERVED_FROM_ROWS)
    perf_cache.clear()

    def episodes(viewer: Viewer, doc_types: list[str] | None = None) -> dict[str, set[str]]:
        out = structured_corpus_search(
            corpus.root, corpus.query, viewer=viewer, top_k=50, doc_types=doc_types
        )
        found: dict[str, set[str]] = defaultdict(set)
        for hit in out["results"]:
            if (episode := _episode_of(hit)) in corpus.review_episodes:
                found[hit["metadata"]["doc_type"]].add(episode)
        return found

    in_review = episodes(Viewer.ADMIN)
    assert {"episode_title", "summary"} <= set(
        in_review
    ), f"the admin's search for a review title found review hits of {sorted(in_review)} only"
    assert episodes(Viewer.PUBLIC) == {}
    for doc_type in sorted(in_review):
        assert episodes(Viewer.PUBLIC, [doc_type]) == {}, doc_type
