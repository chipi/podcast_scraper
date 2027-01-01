"""The graph API's catalogue (ADR-183 decision 11) and the health fields that go with it: the
catalogue is the engine's own constants, and health's corpus revision is read off the event loop."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from podcast_scraper.db import graph
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.app import create_app
from podcast_scraper.server.routes import graph as graph_routes, health

pytestmark = [pytest.mark.unit]


def test_the_catalogue_lists_every_edge_path_preset_and_bound_of_the_engine() -> None:
    got = graph.catalogue()
    assert got["format"] == graph.FORMAT
    assert {e["type"] for e in got["edge_types"]} == {*graph.EDGES, graph.IN_GROUP}
    about = next(e for e in got["edge_types"] if e["type"] == "ABOUT")
    assert about == {
        "type": "ABOUT",
        "class": "descriptive",
        "from": ["Insight"],
        "to": ["Object", "Organization", "Person", "Topic"],
        "item_scoped": True,
    }
    assert set(got["named_paths"]) == set(graph.PATHS)
    assert got["named_paths"]["topic.people"]["seeds"]["Topic"] == [
        [[["ABOUT", "in"]], [["STATED_BY", "out"]]]
    ]
    assert set(got["presets"]) == set(graph.PRESETS)
    assert got["bounds"]["budget"] == {"default": 1_500, "max": 3_000}
    assert got["bounds"]["exclude_items"] == 2_000 and got["bounds"]["node_seeds"] == 50


def test_the_catalogue_route_serves_it_and_health_says_the_graph_api_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_DATA_DIR", str(tmp_path / "appdata"))
    monkeypatch.setattr(health, "_corpus_revision", lambda: 7)
    client = TestClient(create_app(output_dir=tmp_path))
    resp = client.get("/api/graph/catalogue")
    assert resp.status_code == 200 and resp.json() == graph.catalogue()
    # The open catalogue names the preset and gives away nothing of the ontology, which is an
    # admin's: the reference layer's types have a catalogue of their own.
    assert "slice.reference" in resp.json()["presets"] and "reference" not in resp.json()
    assert "security." not in resp.text and "potentially" not in resp.text
    own = client.get("/api/graph/reference/catalogue")
    assert own.status_code == 200 and own.json() == graph.reference_catalogue()
    assert own.headers["cache-control"] == "private, no-cache"
    body = client.get("/api/health").json()
    assert body["graph_api"] is True and body["corpus_revision"] == 7


def test_the_player_serves_no_graph_api_and_health_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_DATA_DIR", str(tmp_path / "appdata"))
    monkeypatch.setenv("PODCAST_SERVE_APP_ONLY", "1")
    # Rows, so the listener posture's files guard (files_listener_guard) stays out of a test of
    # what the posture mounts and gates.
    monkeypatch.setenv("PODCAST_CORPUS_SERVED_FROM_ROWS", "1")
    monkeypatch.setattr(health, "_corpus_revision", lambda: 7)
    client = TestClient(create_app(output_dir=tmp_path))
    assert client.get("/api/graph/catalogue").status_code == 404
    body = client.get("/api/health").json()
    assert body["graph_api"] is False and body["corpus_revision"] is None


def test_the_revision_hold_answers_at_once_and_reads_in_the_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    reads: list[int] = []

    def read() -> int:
        release.wait(5)
        reads.append(1)
        return 41 + len(reads)

    monkeypatch.setattr(health, "_read_corpus_revision", read)
    hold = health._RevisionHold()
    # The first call does not wait for the database; a second call while it reads starts no other.
    assert hold() is None and hold() is None
    release.set()
    for thread in threading.enumerate():
        if thread.name == "health-revision":
            thread.join(5)
    assert hold() == 42 and reads == [1]


def test_the_revision_read_is_none_without_a_corpus_database_or_when_it_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from sqlalchemy.exc import OperationalError

    from podcast_scraper.db import engines
    from podcast_scraper.db.settings import ENV_CORPUS_RO_URL

    monkeypatch.delenv(ENV_CORPUS_RO_URL, raising=False)
    assert health._read_corpus_revision() is None
    monkeypatch.setenv(ENV_CORPUS_RO_URL, "postgresql://nobody@127.0.0.1:1/none")

    def down() -> None:
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(engines, "corpus_ro_engine", down)
    with caplog.at_level("WARNING"):
        assert health._read_corpus_revision() is None
    assert "corpus revision could not be read" in caplog.text


@pytest.mark.integration
def test_the_revision_read_returns_the_databases_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy import create_engine, text

    from podcast_scraper.db import engines
    from podcast_scraper.db.settings import ENV_CORPUS_RO_URL, normalize_url
    from tests._database import worker_database_url

    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    monkeypatch.setenv(ENV_CORPUS_RO_URL, url)
    engines.reset_engines()
    try:
        engine = create_engine(normalize_url(url))
        with engine.connect() as conn:
            expected = conn.execute(
                text("SELECT revision FROM corpus.corpus_revision WHERE id = 1")
            ).scalar_one()
        engine.dispose()
        assert health._read_corpus_revision() == expected
    finally:
        engines.reset_engines()


def test_the_labels_route_names_each_id_it_knows_and_bounds_the_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``GET /api/graph/labels``: the shown label of each written id the rows know, for a viewer
    that holds a topic only by id (plan row 22); an id it does not know is left out."""
    monkeypatch.setenv("APP_DATA_DIR", str(tmp_path / "appdata"))
    asked: list[list[str]] = []
    viewers: list[Viewer] = []

    def labels(ids: list[str], *, viewer: Viewer) -> dict[str, str]:
        asked.append(ids)
        viewers.append(viewer)
        return {"topic:integration-technology": "technology integration"}

    monkeypatch.setattr(graph_routes, "_shown_labels", labels)
    client = TestClient(create_app(output_dir=tmp_path))
    resp = client.get(
        "/api/graph/labels", params=[("ids", "topic:integration-technology"), ("ids", "topic:x")]
    )
    assert resp.status_code == 200
    assert resp.json() == {"labels": {"topic:integration-technology": "technology integration"}}
    assert asked == [["topic:integration-technology", "topic:x"]]
    assert client.get("/api/graph/labels").status_code == 422
    too_many = [("ids", f"topic:{i}") for i in range(graph_routes.MAX_LABEL_IDS + 1)]
    assert client.get("/api/graph/labels", params=too_many).status_code == 422
    assert len(asked) == 1
    # create_app's default posture is the tailnet operator serve: the admin (RFC-138 §3).
    assert viewers == [Viewer.ADMIN]
