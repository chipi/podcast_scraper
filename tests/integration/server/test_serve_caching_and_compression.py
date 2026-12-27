"""A server with nothing in front caches and compresses as nginx does (infra review, items 4 and 5).

The SPA's hashed ``/assets/`` are immutable; its shell and other files revalidate by ETag, and a
client holding the shell gets a 304. Compression is opt-in (``PODCAST_SERVE_GZIP``): a proxy in
front does it outside the Python process.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.responses import Response as FastAPIResponse
from starlette.testclient import TestClient

from podcast_scraper.server import app as server_app, conditional_get, spa
from podcast_scraper.server.app import create_app

pytestmark = [pytest.mark.integration]

_INDEX_HTML = "<!doctype html><html><head><title>Workbench</title></head><body>shell</body></html>"
_SCRIPT = "console.log('x');" * 200


def _client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    static = tmp_path / f"static{len(list(tmp_path.glob('static*')))}"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text(_INDEX_HTML, encoding="utf-8")
    (static / "assets" / "index-abc123.js").write_text(_SCRIPT, encoding="utf-8")
    (static / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    monkeypatch.setenv("APP_DATA_DIR", str(tmp_path / "appdata"))
    return TestClient(create_app(output_dir=None, static_dir=static))


@pytest.mark.parametrize(
    "header, matches",
    [('"a"', True), ('W/"a"', True), ('"b", "a"', True), ("*", True), ('"b"', False), ("", False)],
)
def test_none_match_is_weak_and_star_matches(header: str, matches: bool) -> None:
    assert conditional_get.none_match(header, '"a"') is matches


def test_respond_tags_the_body_and_answers_a_match_with_a_bare_304() -> None:
    first = conditional_get.respond("", b"body", media_type="text/plain", headers={"X": "1"})
    tag = first.headers["etag"]
    assert (first.status_code, first.body, first.headers["x"]) == (200, b"body", "1")
    assert tag == conditional_get.body_etag(b"body")
    again = conditional_get.respond(tag, b"body", media_type="text/plain", headers={"X": "1"})
    assert (again.status_code, again.body, again.headers["etag"]) == (304, b"", tag)
    assert again.headers["x"] == "1"
    other = conditional_get.respond(tag, b"changed", media_type="text/plain")
    assert other.status_code == 200 and other.headers["etag"] != tag


@pytest.mark.parametrize("path", ["/", "/index.html", "/library"])
def test_the_shell_revalidates_and_a_client_holding_it_gets_304(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(tmp_path, monkeypatch)
    first = client.get(path)
    assert first.status_code == 200 and "shell" in first.text
    assert first.headers["cache-control"] == spa.CACHE_REVALIDATE
    assert first.headers["content-type"].startswith("text/html")
    second = client.get(path, headers={"If-None-Match": first.headers["etag"]})
    assert (second.status_code, second.content) == (304, b"")
    assert second.headers["cache-control"] == spa.CACHE_REVALIDATE


def test_hashed_assets_are_immutable_and_other_files_revalidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(tmp_path, monkeypatch)
    asset = client.get("/assets/index-abc123.js")
    assert asset.status_code == 200
    assert asset.headers["cache-control"] == spa.CACHE_HASHED
    held = client.get("/assets/index-abc123.js", headers={"If-None-Match": asset.headers["etag"]})
    assert held.status_code == 304 and held.headers["cache-control"] == spa.CACHE_HASHED
    icon = client.get("/favicon.svg")
    assert icon.status_code == 200 and icon.headers["cache-control"] == spa.CACHE_REVALIDATE
    assert client.get("/assets/missing.js").status_code == 404


def test_compression_is_off_unless_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(server_app.ENV_GZIP, raising=False)
    plain = _client(tmp_path, monkeypatch).get(
        "/assets/index-abc123.js", headers={"Accept-Encoding": "gzip"}
    )
    assert "content-encoding" not in plain.headers
    monkeypatch.setenv(server_app.ENV_GZIP, "1")
    zipped = _client(tmp_path, monkeypatch).get(
        "/assets/index-abc123.js", headers={"Accept-Encoding": "gzip"}
    )
    assert zipped.headers["content-encoding"] == "gzip"
    assert "Accept-Encoding" in zipped.headers["vary"]
    assert zipped.text == _SCRIPT


def test_compression_leaves_small_bodies_and_audio_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(server_app.ENV_GZIP, "1")
    app = FastAPI()

    @app.get("/small")
    def small() -> FastAPIResponse:
        return FastAPIResponse(b"x" * 100, media_type="text/plain")

    @app.get("/audio")
    def audio() -> FastAPIResponse:
        return FastAPIResponse(b"\x00" * 4096, media_type="audio/mpeg")

    @app.get("/text")
    def text() -> FastAPIResponse:
        return FastAPIResponse(b"x" * 4096, media_type="text/plain")

    server_app._install_compression(app)
    client = TestClient(app)
    gzip = {"Accept-Encoding": "gzip"}
    assert client.get("/text", headers=gzip).headers["content-encoding"] == "gzip"
    for path in ("/small", "/audio"):
        assert "content-encoding" not in client.get(path, headers=gzip).headers
