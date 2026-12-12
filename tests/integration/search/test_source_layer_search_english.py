"""A search hit on a translated episode's source layer is served in the query's language (the
operator, 2026-12-12; English since #2776, a8d04af7c), through ``GET /api/search`` over rows: the
route the listener app's search shares
(``structured_corpus_search``). The fixture's p10 (es) is imported into rows, the index is built
from rows with a fake embedder, and only the query's vector is faked.

Player's walk (2026-12-12) found the English never served: the LanceDB tables store no
``index_layer``, so a hit never carried the marker the swap and the lift test, and only tests that
built the hit by hand had it."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any, Iterator, List, Sequence

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")

from podcast_scraper.db import engines  # noqa: E402
from podcast_scraper.db.importers.corpus_items import import_corpus  # noqa: E402
from podcast_scraper.db.schema import corpus_metadata, corpus_revision  # noqa: E402
from podcast_scraper.db.settings import (  # noqa: E402
    ENV_CORPUS_RO_URL,
    ENV_PIPELINE_RW_URL,
    ENV_SERVED_FROM_ROWS,
    normalize_url,
)
from podcast_scraper.publishers import Registry  # noqa: E402
from podcast_scraper.search import hybrid_search  # noqa: E402
from podcast_scraper.search.hybrid_search import lance_index_dir  # noqa: E402
from podcast_scraper.search.two_tier_rows import build_two_tier_index_from_rows  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from tests._database import worker_database_url  # noqa: E402

_P10 = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "app-validation-corpus"
    / "v3"
    / "feeds"
    / "p10"
)
_DIM = 8


def _vector(text: str) -> List[float]:
    return [b / 255.0 for b in hashlib.sha256(text.encode("utf-8")).digest()[:_DIM]]


def _embed(texts: List[str]) -> Sequence[Sequence[float]]:
    return [_vector(t) for t in texts]


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    url = worker_database_url()
    if url is None:
        pytest.skip("no test database URL")
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setenv(ENV_PIPELINE_RW_URL, url)
    monkeypatch.setenv(ENV_CORPUS_RO_URL, url)
    engines.reset_engines()
    eng = create_engine(normalize_url(url))
    try:
        yield eng
    finally:
        with eng.begin() as c:
            for table in reversed(corpus_metadata.sorted_tables):
                if table is corpus_revision:
                    c.execute(corpus_revision.update().values(revision=0))
                else:
                    c.execute(table.delete())
        eng.dispose()
        engines.reset_engines()


@pytest.fixture
def client(engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    root = tmp_path / "corpus"
    shutil.copytree(_P10, root / "feeds" / "p10")
    with engine.begin() as c:
        report = import_corpus(c, root, registry=Registry(publishers=()), unlisted="public")
    assert [r for r in report.refused if r[0].startswith("feeds/")] == []
    build_two_tier_index_from_rows(root, lance_index_dir(root), engine=engine, embed=_embed)
    monkeypatch.setattr(hybrid_search, "_query_vector", lambda q, _model: _vector(q))
    return TestClient(create_app(root, static_dir=False))


def _source_hits(body: dict[str, Any]) -> List[dict[str, Any]]:
    return [r for r in body["results"] if str(r["doc_id"]).endswith(":src")]


def test_a_query_in_the_episodes_language_keeps_the_source_passage(client: TestClient) -> None:
    """The operator, 2026-12-12: "if we search in Spanish, I am ok to get results in Spanish"."""
    body = client.get(
        "/api/search", params={"q": "Construyendo Senderos", "type": "transcript", "top_k": 20}
    ).json()
    hits = _source_hits(body)
    assert hits, [r["doc_id"] for r in body["results"]]
    for hit in hits:
        meta = hit["metadata"]
        assert meta["index_layer"] == "source"
        assert meta["language"] == "es"
        assert "matched_language" not in meta
    assert any("senderos" in h["text"].lower() for h in hits)


def test_an_english_query_that_reaches_the_source_layer_gets_the_english_passage(
    client: TestClient,
) -> None:
    """ "I just don't want results in Spanish if we search in English": the names reach the
    Spanish chunk, and every one of them is in the episode's English too."""
    body = client.get(
        "/api/search", params={"q": "Javier Benavides Cascadia", "type": "transcript", "top_k": 20}
    ).json()
    hits = _source_hits(body)
    assert hits, [r["doc_id"] for r in body["results"]]
    first = next(h for h in hits if h["doc_id"].endswith(":0:src"))
    meta = first["metadata"]
    assert meta["index_layer"] == "source"
    assert meta["language"] == "en"
    assert meta["matched_language"] == "es"
    assert meta["timestamp_start_ms"] == 0
    assert "Welcome back to Trail Sessions" in first["text"]
    for hit in hits:
        assert hit["metadata"]["language"] == "en", hit["doc_id"]
        assert "Bienvenidos" not in hit["text"]
