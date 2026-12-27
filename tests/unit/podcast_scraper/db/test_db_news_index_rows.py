"""The news index's rows from the corpus rows equal the file build's (search.news_index, plan
row 14): the same items, ids, texts, languages and days, through the same row builders."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.publishers import load_registry
from podcast_scraper.search.news_index import (
    news_index_rows_from_rows,
    news_rows,
    news_topic_rows,
)
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

FIXTURE = Path(__file__).resolve().parents[3] / "fixtures" / "app-validation-corpus" / "v3"
PUBLISHERS = FIXTURE.parent / "publishers.fixture.yaml"


def _without_path(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        ({k: v for k, v in r.items() if k != "metadata_relative_path"} for r in rows),
        key=lambda r: r["id"],
    )


def _corpus(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "corpus"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("lance_index"))
    # One item the source does not let us mine: neither build indexes it.
    meta = sorted(root.glob("sources/news_article/*/run_*/metadata/*.metadata.json"))[0]
    doc = json.loads(meta.read_text(encoding="utf-8"))
    doc["mineable"] = False
    meta.write_text(json.dumps(doc), encoding="utf-8")
    return root, str(doc["item_id"])


def test_the_rows_give_the_file_builds_news_rows(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    root, unmined = _corpus(tmp_path)
    report = import_corpus(conn, root, registry=load_registry(PUBLISHERS), unlisted="review")
    # The fixture's person_web names placeholder speakers with no entity: not news.
    assert [r for r in report.refused if "news_article" in r[0]] == []
    news, topics = news_index_rows_from_rows(conn)
    file_news, file_topics = news_rows(root), news_topic_rows(root)
    assert file_news and file_topics, "the fixture holds indexable news with KG topics"
    assert any(r["id"].endswith("#p0") for r in file_news), "and a whole text's paragraphs"
    assert _without_path(news) == _without_path(file_news)
    assert sorted(topics, key=lambda r: r["id"]) == sorted(file_topics, key=lambda r: r["id"])
    assert {r["metadata_relative_path"] for r in news} == {""}
    assert unmined not in {r["item_id"] for r in news}
    assert unmined not in {r["episode_id"] for r in topics}
    conn.rollback()


def test_more_whole_texts_than_one_intent_call_takes_give_the_same_rows(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Every served whole text's paragraphs are read, more items than one by-key call takes, so
    they are read in calls of at most ``MAX_KEYS`` ids (row 31)."""
    from podcast_scraper.db import intents

    root, _unmined = _corpus(tmp_path)
    import_corpus(conn, root, registry=load_registry(PUBLISHERS), unlisted="review")
    monkeypatch.setattr(intents, "MAX_KEYS", 1)
    news, _topics = news_index_rows_from_rows(conn)
    whole = {r["item_id"] for r in news if r["id"].endswith("#p0")}
    assert len(whole) > 1, "the fixture holds two whole texts"
    assert _without_path(news) == _without_path(news_rows(root))
    conn.rollback()


def test_the_topics_are_read_as_topic_nodes_alone_not_whole_kg_artifacts(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The topic rows read only the news items' Topic nodes. Whole KG artifacts for every served
    news item raised the news build's RSS by 135 MiB on rhx's 4,226 items (batch 5, 2026-12-27),
    to keep the Topic nodes and drop the rest."""
    from podcast_scraper.db import artifacts_from_rows

    root, _unmined = _corpus(tmp_path)
    import_corpus(conn, root, registry=load_registry(PUBLISHERS), unlisted="review")
    asked: list[tuple[str, ...]] = []
    nodes = artifacts_from_rows.kg_nodes_from_rows

    def whole(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("whole KG artifacts were read")

    def topic_only(c: Any, item_ids: Any, kinds: Any) -> Any:
        asked.append(tuple(kinds))
        return nodes(c, item_ids, kinds)

    monkeypatch.setattr(artifacts_from_rows, "kg_artifacts_from_rows", whole)
    monkeypatch.setattr(artifacts_from_rows, "kg_nodes_from_rows", topic_only)
    _news, topics = news_index_rows_from_rows(conn)
    assert asked == [("topic",)]
    assert sorted(topics, key=lambda r: r["id"]) == sorted(
        news_topic_rows(root), key=lambda r: r["id"]
    )
    conn.rollback()
