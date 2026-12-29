"""The hosted-photo map is built once per catalog token and still sees a new person_web build."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.server import catalog_cache, relational_view
from tests._corpus_rows import serve_envelopes

pytestmark = [pytest.mark.unit]


@pytest.fixture(autouse=True)
def _clean():
    perf_cache.clear()
    yield
    perf_cache.clear()


def _serve_person_web(monkeypatch: pytest.MonkeyPatch, persons: list[dict]) -> None:
    serve_envelopes(monkeypatch, {"person_web": {"data": {"persons": persons}}})


def test_the_photo_map_follows_person_web_and_is_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = [1.0]
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: token[0])
    _serve_person_web(monkeypatch, [{"person_id": "person:ann", "image_hosted": True}])
    first = relational_view.hosted_photo_urls(tmp_path)
    assert set(first) == {"person:ann"}
    first["person:mallory"] = "/x"  # a caller's edit must not reach the next reader
    assert set(relational_view.hosted_photo_urls(tmp_path)) == {"person:ann"}

    # An enrichment run publishes a new build: the catalog token moves.
    _serve_person_web(
        monkeypatch,
        [
            {"person_id": "person:ann", "image_hosted": True},
            {"person_id": "person:bo", "image_hosted": True},
        ],
    )
    token[0] = 2.0
    assert set(relational_view.hosted_photo_urls(tmp_path)) == {"person:ann", "person:bo"}

    serve_envelopes(monkeypatch, {})
    token[0] = 3.0
    assert relational_view.hosted_photo_urls(tmp_path) == {}


def test_the_photo_map_is_not_rebuilt_while_the_file_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_person_web(monkeypatch, [{"person_id": "person:ann", "image_hosted": True}])
    built: list[int] = []
    real = relational_view._hosted_photos

    def _counting(root: Any) -> Any:
        built.append(1)
        return real(root)

    monkeypatch.setattr(relational_view, "_hosted_photos", _counting)
    for _ in range(3):
        relational_view.hosted_photo_urls(tmp_path)
    assert built == [1]
