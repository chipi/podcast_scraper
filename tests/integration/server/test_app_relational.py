"""Integration tests for the consumer knowledge-card routes (#1095/#1096/#1097).

GET /api/app/persons/{id}, /api/app/topics/{id} (KG co-occurrence cards) and
/api/app/entities/search (exact/near-exact entity resolution) over a real fixture corpus via
TestClient. Mounted at /api/app, separate from the operator API.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from podcast_scraper.server import app_sessions
from podcast_scraper.server.app import create_app
from podcast_scraper.server.app_access import AccessPolicy
from podcast_scraper.server.app_user_store import get_or_create_user

pytestmark = [pytest.mark.integration]


def _write_episode(
    root: Path,
    *,
    stem: str,
    episode_id: str,
    persons: list[tuple[str, str]],
    topics: list[tuple[str, str]],
    published: str = "2024-03-10T00:00:00",
) -> None:
    """Write one episode (metadata + KG with the given person/topic nodes)."""
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    (root / "transcripts").mkdir(parents=True, exist_ok=True)
    doc = {
        "feed": {"feed_id": "myfeed", "title": "My Show", "url": "https://pod.example/feed.xml"},
        "episode": {
            "episode_id": episode_id,
            "title": f"Episode {episode_id}",
            "published_date": published,
            "duration_seconds": 1000,
        },
        "summary": {"title": "Sum", "bullets": ["a"]},
        "content": {"transcript_file_path": f"transcripts/{stem}.txt"},
    }
    (root / "metadata" / f"{stem}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    (root / "transcripts" / f"{stem}.txt").write_text("hello", encoding="utf-8")
    nodes = [{"id": pid, "type": "Person", "properties": {"name": name}} for pid, name in persons]
    nodes += [{"id": tid, "type": "Topic", "properties": {"label": label}} for tid, label in topics]
    kg = {"episode_id": episode_id, "nodes": nodes}
    (root / "metadata" / f"{stem}.kg.json").write_text(json.dumps(kg), encoding="utf-8")


def _write_clusters(root: Path) -> None:
    """A topic_clusters.json making topic:ai and topic:ml siblings of one 'AI' cluster."""
    (root / "search").mkdir(parents=True, exist_ok=True)
    payload = {
        "clusters": [
            {
                "graph_compound_parent_id": "tc:ai",
                "canonical_label": "Artificial Intelligence",
                "members": [
                    {"topic_id": "topic:ai", "label": "AI"},
                    {"topic_id": "topic:ml", "label": "Machine Learning"},
                ],
            }
        ]
    }
    (root / "search" / "topic_clusters.json").write_text(json.dumps(payload), encoding="utf-8")


def _two_episode_corpus(root: Path) -> None:
    # ep1: Jane + Bob discuss AI & ML.  ep2: Jane + Carol discuss AI.
    _write_episode(
        root,
        stem="0001-a",
        episode_id="ep1",
        persons=[("person:jane-doe", "Jane Doe"), ("person:bob", "Bob")],
        topics=[("topic:ai", "AI"), ("topic:ml", "Machine Learning")],
        published="2024-01-01T00:00:00",
    )
    _write_episode(
        root,
        stem="0002-b",
        episode_id="ep2",
        persons=[("person:jane-doe", "Jane Doe"), ("person:carol", "Carol")],
        topics=[("topic:ai", "AI")],
        published="2024-06-01T00:00:00",
    )


def _client(root: Path) -> TestClient:
    data_dir = root / "_appdata"
    app = create_app(root, static_dir=False)
    app.state.session_secret = "test-secret"
    app.state.app_data_dir = data_dir
    app.state.access_policy = AccessPolicy("open", frozenset(), frozenset())
    user = get_or_create_user(data_dir, provider="stub", subject="s", email="u@x.com", name="U")
    client = TestClient(app)
    token = app_sessions.sign({"user_id": user.user_id, "iat": int(time.time())}, "test-secret")
    client.cookies.set(app_sessions.SESSION_COOKIE, token)
    return client


def test_person_card_unknown_is_404(tmp_path: Path) -> None:
    _two_episode_corpus(tmp_path)
    resp = _client(tmp_path).get("/api/app/persons/person:nobody")
    assert resp.status_code == 404


def test_topic_card_unknown_is_404(tmp_path: Path) -> None:
    _two_episode_corpus(tmp_path)
    assert _client(tmp_path).get("/api/app/topics/topic:nope").status_code == 404


def _write_arc_bundle(root: Path, stem: str, publish: str, insight_id: str, label: str) -> None:
    """One bridge+gi+kg episode + an insight_sentiment sidecar (drives the CIL conversation arc)."""
    md = root / "metadata"
    md.mkdir(parents=True, exist_ok=True)
    bridge = {
        "schema_version": "3.0",
        "episode_id": f"ep-{stem}",
        "identities": [
            {"id": "person:a", "type": "person", "sources": {"gi": True}, "display_name": "A"},
            {"id": "topic:ai", "type": "topic", "sources": {"gi": True}, "display_name": "AI"},
        ],
    }
    gi = {
        "schema_version": "3.0",
        "episode_id": f"ep-{stem}",
        "nodes": [
            {"id": insight_id, "type": "Insight", "properties": {"text": "an AI take"}},
            {"id": f"q-{stem}", "type": "Quote", "properties": {"text": "q"}},
        ],
        "edges": [
            {"type": "SPOKEN_BY", "from": f"q-{stem}", "to": "person:a"},
            {"type": "SUPPORTED_BY", "from": insight_id, "to": f"q-{stem}"},
            {"type": "ABOUT", "from": insight_id, "to": "topic:ai"},
        ],
    }
    kg = {"nodes": [{"id": "kg:ep", "type": "Episode", "properties": {"publish_date": publish}}]}
    (md / f"{stem}.bridge.json").write_text(json.dumps(bridge), encoding="utf-8")
    (md / f"{stem}.gi.json").write_text(json.dumps(gi), encoding="utf-8")
    (md / f"{stem}.kg.json").write_text(json.dumps(kg), encoding="utf-8")
    (md / "enrichments").mkdir(parents=True, exist_ok=True)
    (md / "enrichments" / f"{stem}.insight_sentiment.json").write_text(
        json.dumps(
            {"data": {"insights": [{"insight_id": insight_id, "compound": 0.7, "label": label}]}}
        ),
        encoding="utf-8",
    )


def _fixture_client(tmp_path: Path) -> TestClient:
    """A client over the COMMITTED app-validation corpus, writing its app-data to ``tmp_path``.

    NOT ``_client(fixture_root)``: that derives ``data_dir`` as ``<root>/_appdata``, so pointing it
    at the tracked corpus creates ``tests/fixtures/app-validation-corpus/v3/_appdata/`` and leaves
    the fixture dirty after every run. `.gitignore` force-includes that tree, so it shows up as an
    untracked directory in every later `git status` — which is how a committed fixture quietly grows
    a users/ directory nobody meant to add.
    """
    fixture = Path("tests/fixtures/app-validation-corpus/v3")
    if not fixture.is_dir():
        pytest.skip(f"fixture corpus missing: {fixture}")
    data_dir = tmp_path / "_appdata"
    app = create_app(fixture, static_dir=False)
    app.state.session_secret = "test-secret"
    app.state.app_data_dir = data_dir
    app.state.access_policy = AccessPolicy("open", frozenset(), frozenset())
    user = get_or_create_user(data_dir, provider="stub", subject="s", email="u@x.com", name="U")
    client = TestClient(app)
    token = app_sessions.sign({"user_id": user.user_id, "iat": int(time.time())}, "test-secret")
    client.cookies.set(app_sessions.SESSION_COOKIE, token)
    return client


def test_grouping_perspectives_404_on_an_absence_not_a_fault(tmp_path: Path) -> None:
    """A grouping nobody speaks to is a 404, which the client renders as nothing at all.

    `tc:lifelong-learning`'s members are abstract labels ("lifelong learning", "expert interviews")
    that nobody utters aloud, so no member has a speaker-attributable insight. That is an ABSENCE,
    and the section renders nothing rather than an error.
    """
    client = _fixture_client(tmp_path)

    assert client.get("/api/app/themes/tc:lifelong-learning/perspectives").status_code == 404
    assert client.get("/api/app/themes/tc:nope/perspectives").status_code == 404
    # A THEME id is not a storyline — the kind is explicit, never sniffed from the prefix.
    assert client.get("/api/app/storylines/tc:safety-practices/perspectives").status_code == 404


def _named_only_in_news(root: Path, prefix: str) -> dict[str, int]:
    """Entities of ``prefix`` a served news article names (not as its byline author) that appear
    in no episode, each with the number of such articles."""
    from podcast_scraper.server import news_access
    from podcast_scraper.server.kg_index import get_kg_index

    index = get_kg_index(root, viewer=Viewer.ADMIN)
    in_episodes = set(index.person_to_eps) | set(index.topic_to_eps)
    out: dict[str, int] = {}
    for node_id, roles in news_access._node_index(root).items():
        named = sum(1 for role in roles.values() if role != "author")
        canonical = index.canonical_of.get(node_id, node_id)
        if node_id.startswith(prefix) and named and canonical not in in_episodes:
            out[node_id] = named
    return out


#: The fixture's one person an article names (not as its byline author); episodes name him too.
_NEWS_PERSON = "person:skanda-amarnath"


def _news_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    fixture = Path("tests/fixtures/app-validation-corpus/v3").resolve()
    monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", str(fixture.parent / "publishers.fixture.yaml"))
    _fixture_client(tmp_path)
    return fixture


def test_a_topic_named_only_in_news_has_its_card_with_news(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One entity whatever its source (the operator, 2026-12-10): asked with its news, a topic only
    news names has a card carrying its articles, as one an episode names does (prod 1.2: a News
    "Who & what" chip opened ``/api/app/topics/topic:agency-china-spy -> 404``). Without the ask,
    the card still exists and counts its articles without listing them (ADR-188, RFC-139 §6)."""
    from podcast_scraper.server.relational_view import build_topic_card

    fixture = _news_fixture(tmp_path, monkeypatch)
    news_only = _named_only_in_news(fixture, "topic:")
    assert news_only, "the fixture has no topic named only in news; nothing is tested"
    topic_id, articles = sorted(news_only.items())[0]

    hidden = build_topic_card(fixture, topic_id, viewer=Viewer.PUBLIC)
    assert hidden is not None and hidden.episodes == []
    assert hidden.counts == {"news_article": articles}
    card = build_topic_card(fixture, topic_id, news=True, viewer=Viewer.PUBLIC)
    assert card is not None, topic_id
    assert card.id == topic_id and card.label
    assert card.episodes == [] and card.episode_count == 0
    assert card.article_count == articles == len(card.articles)
    assert build_topic_card(fixture, "topic:nobody", news=True, viewer=Viewer.PUBLIC) is None


def test_a_person_in_episodes_and_news_is_one_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same person from an episode and from an article is one entity: asked with its news, the
    card keeps the episodes and adds the articles; without the ask it is the plain card."""
    from podcast_scraper.server.relational_view import build_person_card

    fixture = _news_fixture(tmp_path, monkeypatch)
    plain = build_person_card(fixture, _NEWS_PERSON, viewer=Viewer.PUBLIC)
    card = build_person_card(fixture, _NEWS_PERSON, news=True, viewer=Viewer.PUBLIC)
    assert plain is not None and card is not None
    assert not hasattr(plain, "articles")
    assert [e.slug for e in card.episodes] == [e.slug for e in plain.episodes] != []
    assert card.article_count == 2 == len(card.articles)


def test_a_person_named_only_in_news_has_its_card_with_news(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fixture's news person, with no episode left (what Hilda Sirec is on prod): a card with his
    articles, not None, and with news not shown a card counting them (ADR-188, RFC-139 §6)."""
    from podcast_scraper.server import relational_view

    fixture = _news_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(relational_view, "_person_episodes", lambda *_a, **_k: [])
    hidden = relational_view.build_person_card(fixture, _NEWS_PERSON, viewer=Viewer.PUBLIC)
    assert hidden is not None and hidden.counts == {"news_article": 2}
    card = relational_view.build_person_card(fixture, _NEWS_PERSON, news=True, viewer=Viewer.PUBLIC)
    assert card is not None
    assert card.label == "Skanda Amarnath"
    assert card.episodes == [] and card.episode_count == 0
    assert card.article_count == 2 == len(card.articles)


def test_a_person_joined_under_another_id_is_one_card_with_every_ids_articles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One person, one page (the operator, 2026-12-10): the identity build joins an id an article
    writes to a canonical (prod: a person id from news, joined to the podcast's misspelling of the
    same name). The canonical's card carries the articles naming either id, and the written id's
    card is the canonical's, episodes and articles, not a second page with the articles alone."""
    from podcast_scraper import perf_cache
    from podcast_scraper.server import kg_index
    from podcast_scraper.server.relational_view import build_person_card

    fixture = _news_fixture(tmp_path, monkeypatch)
    canonical = "person:skanda-amarnath-joined"
    monkeypatch.setattr(kg_index, "_canonical_person_ids", lambda _root: {_NEWS_PERSON: canonical})
    perf_cache.clear()

    by_canonical = build_person_card(fixture, canonical, news=True, viewer=Viewer.PUBLIC)
    by_written = build_person_card(fixture, _NEWS_PERSON, news=True, viewer=Viewer.PUBLIC)
    assert by_canonical is not None and by_written is not None
    assert by_canonical.episodes != [] and by_canonical.article_count == 2
    assert by_written.model_dump() == by_canonical.model_dump()
    assert by_written.id == canonical


def _search(client: TestClient, kind: str, q: str) -> list[dict]:
    resp = client.get("/api/app/interests/search", params={"kind": kind, "q": q})
    assert resp.status_code == 200, resp.text
    items: list[dict] = resp.json()["items"]
    return items
