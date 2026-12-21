"""``GET /api/corpus/binary`` and art only a show in review uses (RFC-138 §3, player's G4 review
2026-12-13): the admin's alone. Everyone else (the public, and a creator on the public operator
surface, who reads as the public) gets the unknown ref's 404 and body, so the route is no existence
oracle; the admin's 200 is ``private``. Art a public show also uses is served to all."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import create_engine, insert, update
from sqlalchemy.engine import Connection

from podcast_scraper import perf_cache
from podcast_scraper.db import engines
from podcast_scraper.db.corpus_writer import ensure_source, upsert_item
from podcast_scraper.db.schema import assets, content_items, sources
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

_REVIEW = "https://review-art.example/feed.xml"
_PUBLIC = "https://public-art.example/feed.xml"
_REVIEW_SHARED = "https://review-shared-art.example/feed.xml"
_REVIEW_ONLY_ART = ".podcast_scraper/corpus-art/review-only.webp"
_SHARED_ART = ".podcast_scraper/corpus-art/shared.webp"
_UNKNOWN_ART = ".podcast_scraper/corpus-art/never-written.webp"


def _show(conn: Connection, feed: str, episode: str, audience: str, art: str) -> None:
    doc = {
        "feed": {"feed_id": generate_feed_id(feed), "title": feed},
        "episode": {"episode_id": episode, "title": episode, "published_date": "2024-01-02"},
    }
    source_id = ensure_source(conn, doc)
    upsert_item(conn, doc, source_id, metadata_relpath=f"feeds/{episode}/run/e.metadata.json")
    # Served from rows, a show's art is its source's `artwork` asset (`intents._catalog_rows`).
    asset_id = conn.execute(
        insert(assets)
        .values(
            owner_kind="source",
            owner_id=source_id,
            role="artwork",
            path=art.replace(".podcast_scraper/", "", 1),
            content_type="image/webp",
        )
        .returning(assets.c.asset_id)
    ).scalar_one()
    conn.execute(
        update(sources)
        .where(sources.c.source_id == source_id)
        .values(audience=audience, artwork_asset_id=asset_id)
    )
    conn.execute(
        update(content_items)
        .where(content_items.c.source_id == source_id)
        .values(audience=audience)
    )


@pytest.fixture
def rows(url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:  # noqa: F811
    for name in (ENV_PIPELINE_RW_URL, ENV_CORPUS_RO_URL):
        monkeypatch.setenv(name, url)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    engine = create_engine(normalize_url(url))
    with engine.begin() as conn:
        _show(conn, _REVIEW, "review-e1", "review", _REVIEW_ONLY_ART)
        _show(conn, _PUBLIC, "public-e1", "public", _SHARED_ART)
        _show(conn, _REVIEW_SHARED, "review-e2", "review", _SHARED_ART)
    engine.dispose()
    for ref in (_REVIEW_ONLY_ART, _SHARED_ART):
        (tmp_path / ref).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / ref).write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
    (tmp_path / "feeds.spec.yaml").write_text(
        f"feeds:\n  - url: {_REVIEW}\n    audience: review\n  - url: {_REVIEW_SHARED}\n"
        f"    audience: review\n  - url: {_PUBLIC}\n",
        encoding="utf-8",
    )
    yield tmp_path
    engines.reset_engines()
    perf_cache.clear("app_catalog_rows")
    _empty_corpus(url)


def _get(root: Path, posture: str | None, relpath: str) -> Response:
    from tests._corpus_rows import corpus_rows_settled

    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    with corpus_rows_settled(), perf_cache.fresh():
        answer: Response = TestClient(app).get(
            "/api/corpus/binary", params={"path": str(root), "relpath": relpath}
        )
    return answer


def test_the_public_gets_review_only_art_as_an_unknown_ref(rows: Path) -> None:
    hidden = _get(rows, "operator_public", _REVIEW_ONLY_ART)
    unknown = _get(rows, "operator_public", _UNKNOWN_ART)
    assert (hidden.status_code, unknown.status_code) == (404, 404)
    assert hidden.json() == unknown.json()


def test_the_admin_gets_review_only_art_privately(rows: Path) -> None:
    answer = _get(rows, None, _REVIEW_ONLY_ART)
    assert answer.status_code == 200
    assert answer.headers["cache-control"].startswith("private")


def test_art_a_public_show_also_uses_is_served_to_the_public(rows: Path) -> None:
    answer = _get(rows, "operator_public", _SHARED_ART)
    assert answer.status_code == 200
    assert "private" not in answer.headers.get("cache-control", "")


def _derived(art: str, kind: str) -> str:
    stem = Path(art).stem
    return f".podcast_scraper/corpus-art/derived/{kind}/{stem}.jpg"


def _write_derived(root: Path) -> None:
    for art in (_REVIEW_ONLY_ART, _SHARED_ART):
        for kind in ("thumb", "medium"):
            (root / _derived(art, kind)).parent.mkdir(parents=True, exist_ok=True)
            (root / _derived(art, kind)).write_bytes(b"\xff\xd8\xff\xe0JFIF")


@pytest.mark.parametrize("kind", ["thumb", "medium"])
def test_the_downscales_of_review_only_art_are_an_unknown_ref_to_the_public(
    rows: Path, kind: str
) -> None:
    """Player's ninth review (2026-12-13): the original was screened, its thumb and medium were
    not, and on prod their stem is the original's sha256, which anyone holding the show's cover
    from its public feed can compute: a leak and an existence oracle."""
    _write_derived(rows)
    hidden = _get(rows, "operator_public", _derived(_REVIEW_ONLY_ART, kind))
    unknown = _get(rows, "operator_public", _derived(_UNKNOWN_ART, kind))
    assert (hidden.status_code, unknown.status_code) == (404, 404)
    assert hidden.json() == unknown.json()
    admin = _get(rows, None, _derived(_REVIEW_ONLY_ART, kind))
    assert admin.status_code == 200
    assert admin.headers["cache-control"].startswith("private")
    shared = _get(rows, "operator_public", _derived(_SHARED_ART, kind))
    assert shared.status_code == 200
    assert "private" not in shared.headers.get("cache-control", "")


def test_art_no_served_item_names_yet_is_an_unknown_ref_to_the_public(rows: Path) -> None:
    """A show just added in review has its cover stored before any item is served, so its art was
    in neither catalog and the deny-list (the admin's art less the public's) let it through; the
    stem is the cover's sha256, computable from the public feed (the fable advisor's review,
    2026-12-14). Anyone but the admin gets only the public catalog's art."""
    orphan = ".podcast_scraper/corpus-art/not-served-yet.webp"
    (rows / orphan).write_bytes(b"RIFF\x00\x00\x00\x00WEBP")
    (rows / _derived(orphan, "thumb")).parent.mkdir(parents=True, exist_ok=True)
    (rows / _derived(orphan, "thumb")).write_bytes(b"\xff\xd8\xff\xe0JFIF")
    for ref in (orphan, _derived(orphan, "thumb")):
        hidden = _get(rows, "operator_public", ref)
        assert hidden.status_code == 404, ref
        assert hidden.json() == _get(rows, "operator_public", _UNKNOWN_ART).json()
        admin = _get(rows, None, ref)
        assert admin.status_code == 200, ref
        assert admin.headers["cache-control"].startswith("private")
