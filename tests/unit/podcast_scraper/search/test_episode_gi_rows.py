"""Search's GI served from rows (``search.episode_gi``): the result filters, the speaker and topic
scopes, the visibility rule and a hit's supporting quotes read each episode's GI built from rows,
by the stated differences (database, 2026-11-30): an insight is shown when its row is
``attributed``, a quote's speaker is the canonical's id and a speaker scope finds the whole group,
and a topic scope matches the labels of the topic's canonical group, hyphen- and
whitespace-insensitively (in file mode too)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.search import corpus_search
from podcast_scraper.search.cli_handlers import (
    _enrich_hit,
    _hit_passes_cli_filters,
    _insight_passes_topic_filter,
)
from podcast_scraper.search.episode_gi import (
    episode_gi,
    file_gi_paths,
    gi_view,
    RowsEpisodeGi,
    speaker_ids,
    topic_key,
)
from podcast_scraper.search.protocol import SearchResult
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _mention,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _insight, _quote, _typed

ID_MAP = {"person:ada": "person:ada-lovelace", "person:countess": "person:ada-lovelace"}


def _corpus(conn: Connection) -> tuple[str, RowsEpisodeGi]:  # noqa: F811
    source = _source(conn)
    item = _item(conn, source, "1", served=1, has_gi=True)
    doc = _document(conn, item)
    canon = _typed(conn, "person:ada-lovelace", "person", "Ada Lovelace")
    alias = _typed(conn, "person:ada", "person", "Ada", canonical_id=canon)
    _typed(conn, "person:countess", "person", "The Countess", canonical_id=canon)
    topic = _typed(
        conn, "topic:fine-tuning-open-source-models", "topic", "fine-tuning open-source models"
    )
    _typed(conn, "topic:model-tuning", "topic", "model tuning", canonical_id=topic)
    shown = _insight(conn, item, doc, "a", 1)
    hidden = _insight(conn, item, doc, "b", 2, surfaceable=False)
    _quote(conn, item, doc, "q1", shown, 1, speaker_id=alias, start_ms=1000, end_ms=1500)
    _quote(conn, item, doc, "q2", hidden, 1, speaker_id=alias)
    _mention(conn, shown, topic, item)
    episode = "item:1"

    @contextmanager
    def connect() -> Iterator[Connection]:
        yield conn

    labels = intents.topic_group_labels(conn)
    return str(episode), RowsEpisodeGi({str(episode): item}, labels, connect)


def _hit(episode: str, source_id: str, doc_type: str = "insight") -> SearchResult:
    return SearchResult(
        doc_id=f"{doc_type}:{source_id}",
        score=1.0,
        metadata={"doc_type": doc_type, "episode_id": episode, "source_id": source_id},
    )


def _passes(hit: SearchResult, gi: Any, **kw: Any) -> bool:
    args: Dict[str, Any] = {
        "feed_substr": None,
        "since_dt": None,
        "speaker_substr": None,
        "topic_substr": None,
        "grounded_only": False,
        "gi_by_episode": gi,
        "id_map": ID_MAP,
        **kw,
    }
    return bool(_hit_passes_cli_filters(hit, **args))


def test_the_topic_group_labels_are_every_label_of_the_canonical_group(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    labels = intents.topic_group_labels(conn)
    both = ["fine-tuning open-source models", "model tuning"]
    assert labels["topic:fine-tuning-open-source-models"] == both
    assert labels["topic:model-tuning"] == both
    conn.rollback()


def test_the_filters_read_the_rows_gi_by_the_stated_rules(conn: Connection) -> None:  # noqa: F811
    episode, gi = _corpus(conn)
    hit = _hit(episode, "insight:a")
    # Speaker: the quote names the canonical; a scope by any id in the group finds it.
    for scope in ("ada-lovelace", "person:ada", "countess"):
        assert _passes(hit, gi, speaker_substr=scope), scope
    assert not _passes(hit, gi, speaker_substr="babbage")
    # Topic: id, label and the group's labels, hyphen- and whitespace-insensitive.
    for scope in ("open source models", "Open-Source  Models", "model tuning", "fine-tuning"):
        assert _passes(hit, gi, topic_substr=scope), scope
    assert not _passes(hit, gi, topic_substr="climate")
    # A quote hit's speaker is read from the episode's GI.
    assert _passes(_hit(episode, "quote:q1", "quote"), gi, speaker_substr="countess")
    assert not _passes(_hit("no-such-episode", "insight:a"), gi, speaker_substr="ada")
    conn.rollback()


def test_the_scopes_and_visibility_from_rows(conn: Connection) -> None:  # noqa: F811
    episode, gi = _corpus(conn)
    scopes = {
        s.insight_id: s
        for e, art in gi.items()
        for s in corpus_search._insight_scopes_from_gi(
            e, art, ID_MAP, rows=True, group_labels=gi.topic_labels
        )
    }
    assert (scopes["insight:a"].visible, scopes["insight:b"].visible) == (True, False)
    assert set(scopes["insight:a"].speakers) == {
        "person:ada-lovelace",
        "person:ada",
        "person:countess",
    }
    assert "open source models" not in scopes["insight:a"].topics
    assert any("open source models" in t for t in scopes["insight:a"].topics)
    assert "model tuning" in scopes["insight:a"].topics
    visible = corpus_search._VisibleInsights(gi)
    assert (episode, "insight:a") in visible and (episode, "insight:b") not in visible
    assert list(visible) == [(episode, "insight:a")]
    conn.rollback()


def test_a_hits_supporting_quotes_come_from_rows(conn: Connection) -> None:  # noqa: F811
    episode, gi = _corpus(conn)
    row = _enrich_hit(_hit(episode, "insight:a"), gi, docs={})
    assert [
        (q["quote_id"], q["speaker_id"], q["timestamp_start_ms"]) for q in row["supporting_quotes"]
    ] == [("quote:q1", "person:ada-lovelace", 1000)]
    assert file_gi_paths(gi) == {}
    assert episode_gi(gi, "no-such-episode") is None
    conn.rollback()


def test_a_file_topic_scope_is_hyphen_and_whitespace_insensitive(tmp_path: Path) -> None:
    art = {
        "nodes": [
            {"id": "insight:i", "type": "Insight", "properties": {}},
            {
                "id": "topic:fine-tuning-open-source-models",
                "type": "Topic",
                "properties": {"label": "fine-tuning open source models"},
            },
        ],
        "edges": [
            {"type": "ABOUT", "from": "insight:i", "to": "topic:fine-tuning-open-source-models"}
        ],
    }
    for scope in ("open-source models", "open source models", "OPEN   SOURCE"):
        assert _insight_passes_topic_filter(art, "insight:i", scope), scope
    assert not _insight_passes_topic_filter(art, "insight:i", "closed source")
    path = tmp_path / "e.gi.json"
    path.write_text(json.dumps(art), encoding="utf-8")
    hit = _hit("e", "insight:i")
    assert _passes(hit, {"e": path}, topic_substr="open-source models")
    assert not _passes(hit, {"e": tmp_path / "missing.gi.json"}, topic_substr="open")
    (tmp_path / "bad.gi.json").write_text("{", encoding="utf-8")
    assert gi_view(tmp_path / "bad.gi.json") is None
    assert topic_key(" Open-Source\tModels ") == "open source models"
    # A kg_topic hit's slug and label compare the same way.
    kg = SearchResult(
        doc_id="kg",
        score=1.0,
        metadata={"doc_type": "kg_topic", "source_id": "topic:open-source-models"},
    )
    assert _passes(kg, {}, topic_substr="open source models")


def test_a_speaker_scope_finds_the_group_only_served_from_rows() -> None:
    assert speaker_ids("person:ada", ID_MAP) == (
        "person:ada",
        "person:ada-lovelace",
        "person:countess",
    )
    assert speaker_ids("person:x", {}) == ("person:x",)
    # In file mode a sibling's id does not find the quote: the files' rule is unchanged.
    art = {
        "nodes": [
            {"id": "insight:i", "type": "Insight", "properties": {}},
            {"id": "quote:q", "type": "Quote", "properties": {"speaker_id": "person:ada"}},
        ],
        "edges": [{"type": "SUPPORTED_BY", "from": "insight:i", "to": "quote:q"}],
    }
    scopes = corpus_search._insight_scopes_from_gi("e", art, ID_MAP)
    assert set(scopes[0].speakers) == {"person:ada", "person:ada-lovelace"}


def test_the_prefilter_keeps_a_kg_topic_by_its_slug(_no_scopes: None) -> None:
    scope = corpus_search._tier_scope(Path("/nowhere"), speaker=None, topic="Open Source Models")
    assert scope is not None
    assert scope["aux"] == {"doc_type": "kg_topic", "source_id__contains": "open-source-models"}


@pytest.fixture
def _no_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpus_search, "_cached_insight_scopes", lambda _root: [])
