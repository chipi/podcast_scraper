"""News's index rows follow its ``IndexSpec`` (#2835): not searchable, no news row (no hit);
without the ``article`` kind, no paragraph row; its topics whatever the spec says (ADR-185).
Today's spec gives today's rows."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.engine import Connection

from podcast_scraper import content_types as ct
from podcast_scraper.db.corpus_keys import NEWS_ARTICLE
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.publishers import load_registry
from podcast_scraper.search.news_index import news_index_rows_from_rows
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_news_index_rows import _corpus, PUBLISHERS


def _imported(conn: Connection, tmp_path: Path) -> None:  # noqa: F811
    root, _unmined = _corpus(tmp_path)
    import_corpus(conn, root, registry=load_registry(PUBLISHERS), unlisted="review")


def test_todays_spec_gives_the_rows_with_no_spec(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _imported(conn, tmp_path)
    spec = ct.content_type(NEWS_ARTICLE).index_spec
    assert spec is not None
    assert news_index_rows_from_rows(conn, spec) == news_index_rows_from_rows(conn)
    conn.rollback()


def test_an_unsearchable_spec_gives_no_news_rows_and_the_same_topics(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _imported(conn, tmp_path)
    news, topics = news_index_rows_from_rows(conn)
    assert news and topics
    hidden, kept = news_index_rows_from_rows(
        conn, ct.IndexSpec(document_kinds=("article",), searchable=False)
    )
    assert (hidden, kept) == ([], topics)
    conn.rollback()


def test_a_spec_without_the_article_kind_gives_no_paragraph_rows(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _imported(conn, tmp_path)
    news, topics = news_index_rows_from_rows(conn)
    assert any("#p" in r["id"] for r in news)
    titles, kept = news_index_rows_from_rows(conn, ct.IndexSpec(document_kinds=(), searchable=True))
    assert titles and not any("#p" in r["id"] for r in titles)
    assert {r["id"] for r in titles} == {r["id"] for r in news if "#p" not in r["id"]}
    assert kept == topics
    conn.rollback()
