"""``GET`` and ``HEAD /api/corpus/media`` and a show in review (RFC-138 §3; the fable advisor's
router sweep, 2026-12-14): the route checked the path only, so a creator on the public operator
surface holding a review episode's media path got its audio, and 200 against 404 said it exists.
Anyone but the admin now gets media only under a feed directory a public show's items live in;
any other path, a show in review's or a show no served item names yet, is the unknown ref's 404."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response

from podcast_scraper import perf_cache
from podcast_scraper.server.app import create_app
from tests.integration.server.test_corpus_binary_review_art import rows  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration]

# The fixture's items live at feeds/<episode>/run/ (test_corpus_binary_review_art._show).
_REVIEW_MEDIA = "feeds/review-e1/run/media/ep.mp3"
_PUBLIC_MEDIA = "feeds/public-e1/run/media/ep.mp3"
_UNSERVED_MEDIA = "feeds/not-served-yet/run/media/ep.mp3"
_UNKNOWN_MEDIA = "feeds/nobody/run/media/ep.mp3"


def _media(root: Path, posture: str | None, relpath: str, method: str = "GET") -> Response:
    from tests._corpus_rows import corpus_rows_settled

    app = create_app(root, static_dir=False)
    if posture is not None:
        app.state.serve_posture = posture
    with corpus_rows_settled(), perf_cache.fresh():
        answer: Response = TestClient(app).request(
            method, "/api/corpus/media", params={"path": str(root), "relpath": relpath}
        )
    return answer


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_a_review_shows_media_is_an_unknown_ref_to_anyone_but_the_admin(
    rows: Path, method: str  # noqa: F811
) -> None:
    for rel in (_REVIEW_MEDIA, _PUBLIC_MEDIA, _UNSERVED_MEDIA):
        (rows / rel).parent.mkdir(parents=True, exist_ok=True)
        (rows / rel).write_bytes(b"ID3test")
    unknown = _media(rows, "operator_public", _UNKNOWN_MEDIA, method)
    assert unknown.status_code == 404
    for rel in (_REVIEW_MEDIA, _UNSERVED_MEDIA):
        hidden = _media(rows, "operator_public", rel, method)
        assert hidden.status_code == 404, rel
        assert hidden.content == unknown.content, rel
        assert _media(rows, None, rel, method).status_code == 200, rel
    assert _media(rows, "operator_public", _PUBLIC_MEDIA, method).status_code == 200
