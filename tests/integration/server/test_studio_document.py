"""Studio reads a catalogued item's stored text, and a written search hit finds its passage.

A test extension registers a memo type that shows its text and a sealed type that does not. The
text is a document no surface may show unless its type says so (ADR-179).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest
from sqlalchemy import create_engine, delete, insert, select, update

from podcast_scraper import content_types as ct, perf_cache
from podcast_scraper.db.schema import (
    content_items,
    documents,
    evidence,
    insight_support,
    insights,
)
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.news_items import NEWS_ARTICLE
from tests._database import worker_database_url
from tests._sample_content_type import ISSUER, MEMO, memo_type, PRIMARY, TRANSPORT
from tests.integration.server.test_studio_content_types import _write, _written

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.server import catalog_cache  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.routes import corpus_item_document  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.app]

SEALED = "test_sealed"
#: Twelve paragraphs; the seventh holds the quote and the passage a search finds.
PARAGRAPHS = [f"Paragraph {n} of the memo." for n in range(12)]
PARAGRAPHS[7] = "Paragraph 7 says the zebra index rose sharply."
BODY = "\n\n".join(PARAGRAPHS) + "\n"
QUOTE = "the zebra index rose"


def _types() -> List[ct.ContentType]:
    memo = memo_type(
        catalogued=True, label="Memos", card_kind="memo", shows_text=True, serves_gi=True
    )
    sealed = memo_type(
        name=SEALED,
        catalogued=True,
        card_kind="filing",
        attribution=None,
        index_spec=None,
        serves_gi=True,
    )
    return [memo, sealed]


@contextmanager
def _installed() -> Iterator[None]:
    extension = Extension(name="memos", content_types=_types, transports=lambda: [TRANSPORT])
    with use_extensions([extension]):
        perf_cache.clear("artifact_listing")
        yield


def _text(root: Path, kind: str, base: str, body: str) -> None:
    folder = root / "sources" / kind / "desk" / "run_20261101-000000" / "transcripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{base}.txt").write_text(body, encoding="utf-8")


def _corpus(root: Path) -> None:
    for kind, base in ((MEMO, "0001 - Memo"), (SEALED, "0001 - Sealed")):
        _write(root, base, _written(kind, 1), kind=kind)
        _text(root, kind, base, BODY)


@contextmanager
def _engine() -> Iterator[Any]:
    url = worker_database_url()
    assert url is not None
    engine = create_engine(url)
    try:
        yield engine
    finally:
        engine.dispose()


def _add_insight(kind: str) -> None:
    """One grounded insight of ``kind``'s item, quoting paragraph 7."""
    start = PARAGRAPHS[7].index(QUOTE)
    with _engine() as engine, engine.begin() as conn:
        item_id, document_id = conn.execute(
            select(documents.c.item_id, documents.c.document_id)
            .join(content_items, content_items.c.item_id == documents.c.item_id)
            .where(content_items.c.content_type == kind, documents.c.kind == PRIMARY)
        ).one()
        insight_id = conn.execute(
            insert(insights)
            .values(
                natural_id=f"insight:{kind}",
                item_id=item_id,
                document_id=document_id,
                insight_type="claim",
                rank=0,
                routing_tag="surface",
                grounded=True,
                text_origin="authored",
                text="The index went up.",
            )
            .returning(insights.c.insight_id)
        ).scalar_one()
        evidence_id = conn.execute(
            insert(evidence)
            .values(
                natural_id=f"quote:{kind}",
                item_id=item_id,
                document_id=document_id,
                start_seq=7,
                start_offset=start,
                end_seq=7,
                end_offset=start + len(QUOTE),
                text=QUOTE,
                section="Outlook",
                page=3,
            )
            .returning(evidence.c.evidence_id)
        ).scalar_one()
        conn.execute(
            insert(insight_support).values(insight_id=insight_id, evidence_id=evidence_id, ord=0)
        )


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    from tests._corpus_rows import corpus_rows_settled

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    _corpus(tmp_path)
    with _installed():
        catalog_cache.cached_catalog(tmp_path, viewer=Viewer.ADMIN)
        _add_insight(MEMO)
        _add_insight(SEALED)
        with corpus_rows_settled():
            yield tmp_path


def _meta(kind: str) -> str:
    base = "0001 - Memo" if kind == MEMO else "0001 - Sealed"
    return f"sources/{kind}/desk/run_20261101-000000/metadata/{base}.metadata.json"


def _ask(root: Path, **params: Any) -> Any:
    client = TestClient(create_app(root, static_dir=False))
    return client.get("/api/corpus/items/document", params={"path": str(root), **params})


def _document(root: Path, **params: Any) -> Dict[str, Any]:
    got = _ask(root, **params)
    assert got.status_code == 200, got.text
    body: Dict[str, Any] = got.json()
    return body


def test_a_type_that_shows_its_text_is_read_in_pages(corpus: Path) -> None:
    first = _document(corpus, metadata_relpath=_meta(MEMO), limit=5)
    assert (first["content_type"], first["text_shown"], first["total_segments"]) == (MEMO, True, 12)
    assert [s["seq"] for s in first["segments"]] == [0, 1, 2, 3, 4]
    pages = [first] + [
        _document(corpus, metadata_relpath=_meta(MEMO), offset=at, limit=5) for at in (5, 10)
    ]
    assert "".join(s["text"] for p in pages for s in p["segments"]) == BODY
    assert [s["seq"] for s in pages[2]["segments"]] == [10, 11]
    for bad in ({"limit": 0}, {"limit": 501}, {"offset": -1}):
        assert _ask(corpus, metadata_relpath=_meta(MEMO), **bad).status_code == 422


def test_the_insights_quote_names_its_place_and_the_entities_are_listed(corpus: Path) -> None:
    body = _document(corpus, metadata_relpath=_meta(MEMO))
    (insight,) = body["insights"]
    (quote,) = insight["quotes"]
    assert (quote["start_seq"], quote["end_seq"], quote["in_text"]) == (7, 7, True)
    assert body["segments"][7]["text"][quote["start_offset"] : quote["end_offset"]] == QUOTE
    assert (quote["section"], quote["page"]) == ("Outlook", 3)
    assert ISSUER in {e["id"] for e in body["entities"]}
    # A later page carries the text alone.
    later = _document(corpus, metadata_relpath=_meta(MEMO), offset=5, context=False)
    assert (later["insights"], later["entities"]) == ([], [])


def test_a_type_that_does_not_show_its_text_gives_none_of_it(corpus: Path) -> None:
    got = _ask(corpus, metadata_relpath=_meta(SEALED), offset=0, limit=500)
    body = got.json()
    assert (body["text_shown"], body["segments"], body["total_segments"]) == (False, [], 0)
    assert body["text_reason"] == "type_does_not_show_text"
    assert "Paragraph 1 of" not in got.text
    assert ISSUER in {e["id"] for e in body["entities"]}
    # Its insights are served (serves_gi); their quotes are the text's own words, so are not.
    (insight,) = body["insights"]
    assert (insight["text"], insight["quotes"]) == ("The index went up.", [])
    assert QUOTE not in got.text


def test_a_passage_opens_the_window_that_holds_it(corpus: Path) -> None:
    body = _document(corpus, metadata_relpath=_meta(MEMO), passage=f"{PRIMARY}.p7", limit=4)
    assert body["target_seq"] == 7
    assert 7 in [s["seq"] for s in body["segments"]]
    assert body["offset"] > 0
    nowhere = _document(corpus, metadata_relpath=_meta(MEMO), passage=f"{PRIMARY}.p99", limit=4)
    assert (nowhere["target_seq"], nowhere["offset"]) == (None, 0)


def test_an_item_is_found_by_its_id_too(corpus: Path) -> None:
    body = _document(corpus, metadata_relpath=_meta(MEMO))
    again = _document(corpus, item_id=body["item_id"])
    assert again["metadata_relative_path"] == _meta(MEMO)
    assert _ask(corpus).status_code == 400


def test_an_item_in_review_is_the_admins_alone(corpus: Path) -> None:
    with _engine() as engine, engine.begin() as conn:
        conn.execute(
            update(content_items)
            .where(content_items.c.content_type == MEMO)
            .values(audience="review")
        )
    perf_cache.clear("studio_catalog_rows")
    app = create_app(corpus, static_dir=False)
    client = TestClient(app)
    params = {"path": str(corpus), "metadata_relpath": _meta(MEMO)}
    assert client.get("/api/corpus/items/document", params=params).status_code == 200
    app.state.serve_posture = "operator_public"
    refused = client.get("/api/corpus/items/document", params=params)
    assert refused.status_code == 404
    assert "zebra" not in refused.text


def test_only_a_catalogued_extension_types_items_are_read(corpus: Path) -> None:
    episode = "feeds/rss_example/run_20261101-000000/metadata/none.metadata.json"
    assert _ask(corpus, metadata_relpath=episode).status_code == 404
    with use_extensions([]):
        perf_cache.clear("studio_catalog_rows")
        assert _ask(corpus, metadata_relpath=_meta(MEMO)).status_code == 404


def test_a_news_item_is_never_read_here(corpus: Path) -> None:
    with _engine() as engine, engine.begin() as conn:
        conn.execute(
            update(content_items)
            .where(content_items.c.content_type == MEMO)
            .values(content_type="news_article")
        )
        item_id = conn.execute(
            select(content_items.c.natural_id).where(content_items.c.content_type == "news_article")
        ).scalar_one()
    perf_cache.clear("studio_catalog_rows")
    for asked in ({"metadata_relpath": _meta(MEMO)}, {"item_id": item_id}):
        got = _ask(corpus, **asked)
        assert got.status_code == 404, got.text
        assert "zebra" not in got.text


def test_a_news_item_is_not_read_here_even_when_news_is_listed(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _engine() as engine, engine.begin() as conn:
        conn.execute(
            update(content_items)
            .where(content_items.c.content_type == MEMO)
            .values(content_type=NEWS_ARTICLE)
        )
    for module in (catalog_cache, corpus_item_document):
        monkeypatch.setattr(module, "catalogued_types", lambda: (NEWS_ARTICLE, SEALED))
    perf_cache.clear("studio_catalog_rows")
    listed = {
        r.metadata_relative_path: r.content_type
        for r in catalog_cache.studio_catalog(corpus, viewer=Viewer.ADMIN)
    }
    assert listed[_meta(MEMO)] == NEWS_ARTICLE
    got = _ask(corpus, metadata_relpath=_meta(MEMO))
    assert got.status_code == 404, got.text
    assert "zebra" not in got.text
    assert _ask(corpus, metadata_relpath=_meta(SEALED)).status_code == 200


def test_a_written_search_hit_names_its_item_and_the_best_passage(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.search import two_tier_indexer
    from podcast_scraper.search.hybrid_search import lance_index_dir
    from podcast_scraper.search.two_tier_rows import build_two_tier_index_from_rows
    from podcast_scraper.server.routes import search as search_route
    from tests.integration.search.test_written_index import _Embed
    from tests.integration.search.test_written_search import MODEL

    # The index build refuses GI rows without the insight stage's hook; this test reads none.
    with _engine() as engine, engine.begin() as conn:
        conn.execute(delete(insights))
    embed = _Embed()
    with _engine() as engine:
        build_two_tier_index_from_rows(corpus, lance_index_dir(corpus), engine=engine, embed=embed)
    monkeypatch.setattr(
        two_tier_indexer, "_embed", lambda text, _model, allow_download: list(embed([text])[0])
    )
    (hit,) = search_route._written_hits(corpus, "zebra", MEMO, 5, None, MODEL, viewer=Viewer.ADMIN)
    assert hit.written_item is not None
    assert hit.written_item.metadata_relative_path == _meta(MEMO)
    assert hit.written_item.passage == f"{PRIMARY}.p7"
    assert "zebra" not in hit.model_dump_json()
