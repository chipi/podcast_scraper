"""An operator-plane route reads as the admin only on the tailnet operator serve (RFC-138 §3):
``viewer_access.operator_viewer``. With the posture ``full`` a show in review is in the catalog
list and has its signals; on any other posture, with nobody signed in, it reads as the public and
the show is not, and has none."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, insert, select, update

from podcast_scraper import perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.schema import content_items, entities, item_nodes, sources
from podcast_scraper.db.settings import (
    ENV_CORPUS_RO_URL,
    ENV_PIPELINE_RW_URL,
    ENV_SERVED_FROM_ROWS,
    normalize_url,
)
from podcast_scraper.server.app import create_app
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration]

_FEED = "https://operator-viewer.example/feed.xml"
_EPISODE = "op-viewer-e1"


@pytest.fixture
def rows(url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:  # noqa: F811
    for name in (ENV_PIPELINE_RW_URL, ENV_CORPUS_RO_URL):
        monkeypatch.setenv(name, url)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    engine = create_engine(normalize_url(url))
    doc = {
        "feed": {"feed_id": generate_feed_id(_FEED), "title": "Show"},
        "episode": {"episode_id": _EPISODE, "title": "E1", "published_date": "2024-01-02"},
    }
    with engine.begin() as conn:
        source_id = ensure_source(conn, doc)
        upsert_item(conn, doc, source_id, metadata_relpath="feeds/show/run/e1.metadata.json")
        conn.execute(update(sources).values(audience="review"))
        conn.execute(update(content_items).values(audience="review", has_kg=True))
        topic = conn.execute(
            insert(entities)
            .values(natural_id="topic:tides", type="topic", label="Tides", normalized_label="tides")
            .returning(entities.c.entity_id)
        ).scalar_one()
        item = conn.execute(select(content_items.c.item_id)).scalar_one()
        conn.execute(insert(item_nodes).values(item_id=item, entity_id=topic, position=0))
    engine.dispose()
    (tmp_path / "feeds.spec.yaml").write_text(
        f"feeds:\n  - url: {_FEED}\n    audience: review\n", encoding="utf-8"
    )
    yield tmp_path
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    _empty_corpus(url)


def _listed(root: Path, posture: str | None) -> list[str]:
    """The episode ids ``GET /api/corpus/episodes`` lists, the app's posture set after boot."""
    from tests._corpus_rows import corpus_rows_settled

    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    with corpus_rows_settled(), perf_cache.fresh():
        answer = TestClient(app).get("/api/corpus/episodes", params={"path": str(root)})
    assert answer.status_code == 200, answer.text
    return [item["episode_id"] for item in answer.json()["items"]]


def test_the_tailnet_operator_serve_lists_the_show_in_review(rows: Path) -> None:
    assert _listed(rows, None) == [_EPISODE]


def test_the_public_posture_without_a_user_does_not_list_it(rows: Path) -> None:
    assert _listed(rows, "operator_public") == []


def _signals(root: Path, posture: str | None) -> Any:
    from tests._corpus_rows import corpus_rows_settled

    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    with corpus_rows_settled(), perf_cache.fresh():
        answer = TestClient(app).get(
            "/api/corpus/feed-signals",
            params={"path": str(root), "feed_id": generate_feed_id(_FEED)},
        )
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_the_admin_reads_the_signals_of_a_show_in_review(rows: Path) -> None:
    """RFC-138 P12: an admin reads a show in review everywhere a listener reads a public one."""
    signals = _signals(rows, None)
    assert signals["episode_count"] == 1
    assert [t["topic_id"] for t in signals["top_topics"]] == ["topic:tides"]


def test_the_public_reads_no_signals_of_a_show_in_review(rows: Path) -> None:
    signals = _signals(rows, "operator_public")
    assert (signals["episode_count"], signals["top_topics"]) == (0, [])


def test_compute_feed_signals_reads_as_the_viewer_it_is_given(rows: Path) -> None:
    from podcast_scraper.db.viewer import Viewer
    from podcast_scraper.server.feed_signals import compute_feed_signals
    from tests._corpus_rows import corpus_rows_settled

    with corpus_rows_settled(), perf_cache.fresh():
        admin = compute_feed_signals(rows, generate_feed_id(_FEED), viewer=Viewer.ADMIN)
        public = compute_feed_signals(rows, generate_feed_id(_FEED), viewer=Viewer.PUBLIC)
    assert (admin.episode_count, public.episode_count) == (1, 0)


def _signed_in_lists(
    root: Path,
    db_url: str,
    monkeypatch: pytest.MonkeyPatch,
    who: str,
    grant: str | None,
    *,
    show_review: bool = False,
) -> tuple[list[str], list[str]]:
    """The episode ids and feed ids ``GET /api/corpus/episodes`` and ``/api/corpus/feeds`` give a
    user signed in on the public operator surface, where the corpus routes are gated to creator and
    up (``require_viewer_access``), with "Show items in review" set as given."""
    from podcast_scraper.server.app_access import AccessPolicy
    from podcast_scraper.server.app_oauth import MockOAuthProvider
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.delenv("PODCAST_SERVE_APP_ONLY", raising=False)
    monkeypatch.setenv("PODCAST_SERVE_OPERATOR_PUBLIC", "1")
    # The rows fixture reset the engines, so app state (the signed-in users) is pointed back here.
    monkeypatch.setenv("PODCAST_DATABASE_URL", db_url)
    app = create_app(root, static_dir=False)
    app.state.session_secret = "test-secret"
    app.state.app_data_dir = root / "appdata"
    app.state.access_policy = AccessPolicy("open", frozenset(), frozenset())
    app.state.oauth_provider = MockOAuthProvider()
    app.state.admin_emails = frozenset({"boss@e2e.local"})
    client = TestClient(app)
    params = {"as": who} if grant is None else {"as": who, "grant": grant}
    client.get("/api/app/auth/login", params=params, follow_redirects=True)
    if show_review:
        prefs = {"preferences": {"show_items_in_review": True}}
        assert client.patch("/api/app/preferences", json=prefs).status_code == 200
    with corpus_rows_settled(), perf_cache.fresh():
        episodes = client.get("/api/corpus/episodes", params={"path": str(root)})
        feeds = client.get("/api/corpus/feeds", params={"path": str(root)})
    assert (episodes.status_code, feeds.status_code) == (200, 200), (episodes.text, feeds.text)
    return (
        [item["episode_id"] for item in episodes.json()["items"]],
        [f["feed_id"] for f in feeds.json()["feeds"]],
    )


def test_a_creator_on_the_public_operator_surface_lists_no_show_in_review(
    rows: Path, url: str, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """RFC-138 §6.1 (e): the Workbench's corpus routes admit a creator, who reads as the public,
    "Show items in review" or not."""
    assert _signed_in_lists(rows, url, monkeypatch, "maker", "creator") == ([], [])
    assert _signed_in_lists(rows, url, monkeypatch, "maker", "creator", show_review=True) == (
        [],
        [],
    )


def test_an_admin_on_the_public_operator_surface_lists_the_show_in_review_once_they_turn_it_on(
    rows: Path, url: str, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Batch 4: "Show items in review" is off by default, and off the admin reads as the public."""
    assert _signed_in_lists(rows, url, monkeypatch, "boss", None) == ([], [])
    assert _signed_in_lists(rows, url, monkeypatch, "boss", None, show_review=True) == (
        [_EPISODE],
        [generate_feed_id(_FEED)],
    )
