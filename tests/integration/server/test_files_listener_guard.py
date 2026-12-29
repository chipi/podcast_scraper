"""A listener-facing deployment served from files refuses a non-admin's corpus request with a 503
(``server/files_listener_guard.py``; database's ruling, 2026-12-18).

Files hold no show audience, so the readers that walk them corpus-wide answered a listener with a
show in review's content: the artifact listing below names its episodes, and Player's topic
perspectives named its speakers (21 on files against 19 on rows). The committed corpus with its
biggest show in review, as ``test_audience_filter_routes`` puts it.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server import app_sessions  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.app_user_store import create_user  # noqa: E402
from podcast_scraper.server.catalog_cache import cached_catalog  # noqa: E402
from podcast_scraper.server.files_listener_guard import REASON  # noqa: E402
from podcast_scraper.server.spa import SpaStaticFiles  # noqa: E402
from tests.integration.server.test_audience_filter_routes import Corpus, corpus  # noqa: F401,E402

pytestmark = [pytest.mark.integration]

_LISTENER_POSTURES = ["app_only", "operator_public"]


@pytest.fixture
def on_files(corpus: Corpus, monkeypatch: pytest.MonkeyPatch) -> Iterator[Corpus]:  # noqa: F811
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS)
    perf_cache.clear()
    yield corpus
    perf_cache.clear()


def _app(root: Path, tmp_path: Path, posture: str) -> FastAPI:
    app = create_app(root, static_dir=False)
    app.state.serve_posture = posture
    app.state.session_secret = "test-secret"
    app.state.app_data_dir = tmp_path / "appdata"
    return app


def _client(app: FastAPI, role: str | None) -> TestClient:
    client = TestClient(app)
    if role is not None:
        user = create_user(
            app.state.app_data_dir,
            provider="mock",
            subject=f"guard-{role}",
            email=f"guard-{role}@x.io",
            name=role,
            role=role,
        )
        cookie = app_sessions.sign(
            {"user_id": user.user_id, "iat": int(time.time())}, "test-secret"
        )
        client.cookies.set(app_sessions.SESSION_COOKIE, cookie)
    return client


def _review_artifacts(corpus: Corpus) -> set[str]:  # noqa: F811
    """The review show's KG files: the listing's own kind (GI is an installed stage's)."""
    return {
        row.kg_relative_path
        for row in cached_catalog(corpus.root, viewer=Viewer.ADMIN)
        if row.episode_id in corpus.review_episodes and row.kg_relative_path
    }


def _public_artifacts(corpus: Corpus) -> set[str]:  # noqa: F811
    """The KG files of the shows not in review."""
    return {
        row.kg_relative_path
        for row in cached_catalog(corpus.root, viewer=Viewer.PUBLIC)
        if row.kg_relative_path
    }


@pytest.mark.parametrize("posture", _LISTENER_POSTURES)
@pytest.mark.parametrize("role", [None, "listener", "creator"])
def test_on_files_a_non_admin_on_a_listener_posture_is_refused(
    on_files: Corpus, tmp_path: Path, posture: str, role: str | None
) -> None:
    review = _review_artifacts(on_files)
    assert review, "the corpus put no artifact in review"
    client = _client(_app(on_files.root, tmp_path, posture), role)
    r = client.get("/api/artifacts", params={"path": str(on_files.root)})
    leaked = (
        review & {a["relative_path"] for a in r.json()["artifacts"]} if r.status_code == 200 else ()
    )
    assert r.status_code == 503, f"{r.status_code}: {len(leaked)} of a show in review's artifacts"
    assert r.json()["detail"] == REASON


@pytest.mark.parametrize("posture", _LISTENER_POSTURES)
@pytest.mark.parametrize("path", ["/og/page/topic/any", "/og/topic/any.png", "/api/search"])
def test_on_files_every_corpus_surface_refuses_an_anonymous_caller(
    on_files: Corpus, tmp_path: Path, posture: str, path: str
) -> None:
    r = _client(_app(on_files.root, tmp_path, posture), None).get(
        path, params={"path": str(on_files.root), "q": on_files.query}
    )
    assert r.status_code == 503, r.text


@pytest.mark.parametrize("posture", _LISTENER_POSTURES)
def test_on_files_an_admin_is_served(on_files: Corpus, tmp_path: Path, posture: str) -> None:
    client = _client(_app(on_files.root, tmp_path, posture), "admin")
    r = client.get("/api/artifacts", params={"path": str(on_files.root)})
    assert r.status_code == 200, r.text
    listed = {a["relative_path"] for a in r.json()["artifacts"]}
    # An admin reads as the public until "Show items in review" is on (viewer_of), so the show in
    # review is withheld from this listing as it is from every listener's.
    assert _public_artifacts(on_files) and _public_artifacts(on_files) <= listed
    assert not _review_artifacts(on_files) & listed


def test_on_files_the_tailnet_operator_serve_is_unchanged(on_files: Corpus, tmp_path: Path) -> None:
    r = _client(_app(on_files.root, tmp_path, "full"), None).get(
        "/api/artifacts", params={"path": str(on_files.root)}
    )
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("posture", _LISTENER_POSTURES)
def test_on_rows_a_listener_posture_is_served(
    corpus: Corpus, tmp_path: Path, posture: str  # noqa: F811
) -> None:
    r = _client(_app(corpus.root, tmp_path, posture), None).get(
        "/api/artifacts", params={"path": str(corpus.root)}
    )
    assert r.status_code == 200, r.text
    assert not _review_artifacts(corpus) & {a["relative_path"] for a in r.json()["artifacts"]}


@pytest.mark.parametrize("posture", _LISTENER_POSTURES)
@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/api/health", 200),
        ("/api/version", 200),
        ("/api/app/auth/status", 200),
        ("/api/app/me", 401),
        ("/api/app/preferences", 401),
    ],
)
def test_on_files_sign_in_health_and_the_account_stay_open(
    on_files: Corpus, tmp_path: Path, posture: str, path: str, status: int
) -> None:
    r = _client(_app(on_files.root, tmp_path, posture), None).get(path)
    assert r.status_code == status, r.text


@pytest.mark.parametrize(("posture", "injected"), [("app_only", False), ("full", True)])
def test_on_files_a_listener_postures_document_carries_no_og_tags(
    on_files: Corpus, posture: str, injected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from podcast_scraper.server.og import build as og_build

    built: list[str] = []

    def _meta(_root: Path, kind: str, ident: str) -> object:
        built.append(f"{kind}/{ident}")
        return None

    monkeypatch.setattr(og_build, "build_og_meta", _meta)
    app = create_app(on_files.root, static_dir=False)
    app.state.serve_posture = posture
    spa = SpaStaticFiles.__new__(SpaStaticFiles)
    asyncio.run(spa._og_document("<html></html>", "/topic/any", {"app": app, "headers": []}))
    assert bool(built) is injected
