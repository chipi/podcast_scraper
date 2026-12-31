"""Transcript search hits are hydrated from the corpus rows only (r-search slice 3): the text,
times, titles and speakers come from ``search_chunks`` cut from ``segments``, and a hit with no
row, or whose item is not served or is withheld, is dropped."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pytest
from sqlalchemy import insert, update
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import content_items, search_chunks, segments
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import corpus_search
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _source,
    conn,
    url,
)


def _hit(doc_id: str, doc_type: str = "transcript", **meta: Any) -> Dict[str, Any]:
    return {
        "doc_id": doc_id,
        "score": 1.0,
        "text": "index text",
        "metadata": {
            "doc_type": doc_type,
            "timestamp_start_ms": 0,
            "timestamp_end_ms": 0,
            "episode_title": "File title",
            "feed_title": "File show",
            **meta,
        },
    }


def _chunk(natural_id: str, **fields: Any) -> Dict[str, Any]:
    return {
        "natural_id": natural_id,
        "served": 1,
        "withheld": False,
        "audience": "public",
        "text": "row text",
        "start_ms": 1500,
        "end_ms": 4000,
        "title": "Row title",
        "source_title": "Row show",
        "speakers": ["person:ann"],
        "speaker_names": {"person:ann": "Ann"},
        **fields,
    }


def test_a_transcript_hit_takes_its_rows_and_other_hits_are_untouched() -> None:
    calls: List[List[str]] = []

    def fetch(ids: List[str]) -> List[Dict[str, Any]]:
        calls.append(ids)
        return [_chunk("chunk:a:0"), _chunk("chunk:a:1", start_ms=2000, end_ms=None)]

    insight = _hit("insight:1", doc_type="insight")
    rows = [_hit("chunk:a:0"), insight, _hit("chunk:a:1"), _hit("chunk:a:0")]
    out = corpus_search._hydrate_transcript_hits(rows, fetch, viewer=Viewer.PUBLIC)
    assert calls == [["chunk:a:0", "chunk:a:1"]]
    assert [r["doc_id"] for r in out] == ["chunk:a:0", "insight:1", "chunk:a:1", "chunk:a:0"]
    first = out[0]
    assert first["text"] == "row text"
    assert first["metadata"] == {
        "doc_type": "transcript",
        "timestamp_start_ms": 1500,
        "timestamp_end_ms": 4000,
        "episode_title": "Row title",
        "feed_title": "Row show",
        "speakers": ["person:ann"],
        "speaker_names": {"person:ann": "Ann"},
    }
    # An untimed end: no end time rather than the index's 0.
    assert "timestamp_end_ms" not in out[2]["metadata"]
    assert out[2]["metadata"]["timestamp_start_ms"] == 2000
    assert out[1] is insight and insight["text"] == "index text"


def test_a_hit_with_no_row_an_unserved_or_a_withheld_item_is_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    corpus_search.HYDRATION_DROPS.clear()

    def fetch(ids: List[str]) -> List[Dict[str, Any]]:
        return [
            _chunk("chunk:kept:0"),
            _chunk("chunk:unserved:0", served=0),
            _chunk("chunk:withheld:0", withheld=True),
        ]

    rows = [
        _hit("chunk:kept:0"),
        _hit("chunk:unserved:0"),
        _hit("chunk:withheld:0"),
        _hit("chunk:stale:0"),
    ]
    with caplog.at_level("WARNING", logger=corpus_search.__name__):
        kept = corpus_search._hydrate_transcript_hits(rows, fetch, viewer=Viewer.PUBLIC)
    assert [r["doc_id"] for r in kept] == ["chunk:kept:0"]
    # Counted by reason; a hit with no row is logged, so a deploy whose search_chunks is not
    # filled shows in the logs (database's review of #2633).
    assert corpus_search.HYDRATION_DROPS == {"no_row": 1, "not_served": 1, "withheld": 1}
    assert "1 of 4 transcript hits have no search_chunks row" in caplog.text
    caplog.clear()
    corpus_search._hydrate_transcript_hits([_hit("chunk:withheld:0")], fetch, viewer=Viewer.PUBLIC)
    assert "no search_chunks row" not in caplog.text


def test_a_hit_of_a_show_in_review_is_shown_to_the_admin_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """RFC-138: the index holds every audience's chunks, so the hydration is where a public reader
    loses a show in review; the drop has its own reason, not the missing-row warning."""

    def fetch(ids: List[str]) -> List[Dict[str, Any]]:
        return [_chunk("chunk:pub:0"), _chunk("chunk:rev:0", audience="review")]

    corpus_search.HYDRATION_DROPS.clear()
    with caplog.at_level("WARNING", logger=corpus_search.__name__):
        public = corpus_search._hydrate_transcript_hits(
            [_hit("chunk:pub:0"), _hit("chunk:rev:0")], fetch, viewer=Viewer.PUBLIC
        )
    assert [r["doc_id"] for r in public] == ["chunk:pub:0"]
    assert corpus_search.HYDRATION_DROPS == {"in_review": 1}
    assert "no search_chunks row" not in caplog.text
    admin = corpus_search._hydrate_transcript_hits(
        [_hit("chunk:pub:0"), _hit("chunk:rev:0")], fetch, viewer=Viewer.ADMIN
    )
    assert [r["doc_id"] for r in admin] == ["chunk:pub:0", "chunk:rev:0"]


def test_any_hit_of_an_episode_in_review_is_dropped_for_the_public(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RFC-138: a summary, title or KG hit carries the index's own text, and the index is built
    over every audience, so the catalog fill drops a hit whose episode is in review for a viewer
    who does not see review; a hit with no episode (a storyline) is kept."""
    from contextlib import nullcontext

    from podcast_scraper.db import engines, intents

    items = {
        "episode:pub": {
            "natural_id": "episode:pub",
            "item_id": 1,
            "audience": "public",
            "served": 1,
        },
        "episode:rev": {
            "natural_id": "episode:rev",
            "item_id": 2,
            "audience": "review",
            "served": 1,
        },
    }
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", lambda _e: nullcontext(None))
    monkeypatch.setattr(
        intents, "items_by_natural_ids", lambda _c, ids: [items[i] for i in ids if i in items]
    )
    monkeypatch.setattr(corpus_search, "_catalog_by_item", lambda _d, *, viewer: {})

    def page() -> List[Dict[str, Any]]:
        return [
            _hit("s1", doc_type="summary", episode_id="episode:pub"),
            _hit("s2", doc_type="summary", episode_id="episode:rev"),
            _hit("k1", doc_type="kg_topic", episode_id="episode:rev"),
            _hit("st", doc_type="storyline"),
        ]

    corpus_search.HYDRATION_DROPS.clear()
    public = corpus_search._fill_from_catalog(page(), Path("/c"), viewer=Viewer.PUBLIC)
    assert [r["doc_id"] for r in public] == ["s1", "st"]
    assert corpus_search.HYDRATION_DROPS == {"in_review": 2}
    admin = corpus_search._fill_from_catalog(page(), Path("/c"), viewer=Viewer.ADMIN)
    assert [r["doc_id"] for r in admin] == ["s1", "s2", "k1", "st"]


def test_no_transcript_hit_reads_no_rows() -> None:
    def fetch(ids: List[str]) -> List[Dict[str, Any]]:
        raise AssertionError("no transcript hit, no read")

    rows = [_hit("insight:1", doc_type="insight")]
    assert corpus_search._hydrate_transcript_hits(rows, fetch, viewer=Viewer.PUBLIC) == rows


def test_the_rows_are_read_in_calls_of_at_most_500_ids(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    source = _source(conn, title="The Show")
    item = _item(conn, source, "1", served=1)
    document = _document(conn, item)
    conn.execute(
        insert(segments).values(
            item_id=item, document_id=document, seq=0, start_ms=0, end_ms=1000, text="Hello."
        )
    )
    ids = [f"chunk:s__1:{n}" for n in range(1201)]
    conn.execute(
        insert(search_chunks),
        [
            {
                "natural_id": natural_id,
                "item_id": item,
                "document_id": document,
                "start_seq": 0,
                "start_offset": 0,
                "end_seq": 0,
                "end_offset": 5,
                "speakers": [],
            }
            for natural_id in ids
        ],
    )
    conn.execute(
        update(content_items).where(content_items.c.item_id == item).values(withheld=False)
    )

    class _Engine:
        def connect(self) -> Any:
            class _Hold:
                def __enter__(self) -> Connection:
                    return conn

                def __exit__(self, *exc: object) -> None:
                    return None

            return _Hold()

    sizes: List[int] = []
    from podcast_scraper.db import engines, intents

    real = intents.chunks_by_natural_ids

    def counted(c: Connection, batch: List[str]) -> List[Dict[str, Any]]:
        sizes.append(len(batch))
        return real(c, batch)

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine())
    monkeypatch.setattr(intents, "chunks_by_natural_ids", counted)
    found = corpus_search._chunk_rows(ids)
    assert sizes == [500, 500, 201]
    assert len(found) == 1201
    assert {r["text"] for r in found} == {"Hello"}
    assert all(r["withheld"] is False for r in found)
    conn.rollback()


def _shown_quote(natural_id: str, **fields: Any) -> Dict[str, Any]:
    return {
        "natural_id": natural_id,
        "text": "row quote",
        "start_ms": 1200,
        "end_ms": 3400,
        "speaker_natural_id": "person:ann",
        "speaker": "Ann",
        "item_natural_id": "episode:1",
        **fields,
    }


def test_a_quote_hit_takes_its_row_and_one_the_rows_do_not_show_is_dropped() -> None:
    """Plan row 22 (H2): a quote hit's text and times come from ``evidence``, and only a quote
    ``quote_shown`` shows (one supporting a shown insight) is kept, not the index's payload."""
    corpus_search.HYDRATION_DROPS.clear()
    calls: List[List[str]] = []

    def fetch(ids: List[str]) -> List[Dict[str, Any]]:
        calls.append(ids)
        return [_shown_quote("quote:a", end_ms=None)]

    chunk = _hit("chunk:a:0")
    rows = [
        _hit("q1", doc_type="quote", source_id="quote:a"),
        chunk,
        _hit("q2", doc_type="quote", source_id="quote:hidden"),
        _hit("q3", doc_type="quote"),
    ]
    out = corpus_search._hydrate_quote_hits(rows, fetch, viewer=Viewer.ADMIN)
    assert calls == [["quote:a", "quote:hidden"]]
    assert [r["doc_id"] for r in out] == ["q1", "chunk:a:0"]
    assert out[0]["text"] == "row quote"
    assert out[0]["metadata"]["timestamp_start_ms"] == 1200
    assert "timestamp_end_ms" not in out[0]["metadata"]
    assert out[1] is chunk
    assert corpus_search.HYDRATION_DROPS == {"quote_not_shown": 2}


def test_no_quote_hit_reads_no_quote_rows() -> None:
    def fetch(ids: List[str]) -> List[Dict[str, Any]]:
        raise AssertionError("no quote hit, no read")

    rows = [_hit("chunk:a:0")]
    assert corpus_search._hydrate_quote_hits(rows, fetch, viewer=Viewer.ADMIN) == rows


@pytest.mark.parametrize(
    ("reader", "intent"),
    [
        ("_chunk_rows", "chunks_by_natural_ids"),
        ("_quote_rows", "quotes_by_natural_ids"),
        ("_lift_rows", "transcript_lifts"),
    ],
)
def test_the_rows_are_read_in_calls_of_the_intents_own_cap(
    reader: str, intent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The readers chunk by ``intents.MAX_KEYS`` as it is when they run, not by a copy of it
    (row 31)."""
    from contextlib import nullcontext

    from podcast_scraper.db import engines, intents

    sizes: List[int] = []

    def counted(_conn: Any, batch: List[str], **_k: Any) -> Any:
        sizes.append(len(batch))
        return {} if intent == "transcript_lifts" else []

    monkeypatch.setattr(
        engines,
        "corpus_ro_engine",
        lambda: type("E", (), {"connect": lambda self: nullcontext(None)})(),
    )
    monkeypatch.setattr(intents, intent, counted)
    monkeypatch.setattr(intents, "MAX_KEYS", 2)
    ask = {} if reader == "_chunk_rows" else {"viewer": Viewer.ADMIN}
    getattr(corpus_search, reader)([f"chunk:s__1:{n}" for n in range(5)], **ask)
    assert sizes == [2, 2, 1]


def _translated_episode(conn: Connection) -> tuple[int, int, int]:  # noqa: F811
    """A Spanish episode translated to English (#2776): its ``raw`` document is the Spanish source
    (the index's source layer) and its ``en`` document the English render, on the same audio
    timeline but cut differently (the render is per sentence, the source per turn)."""
    source = _source(conn, title="Sesiones de Sendero")
    item = _item(conn, source, "es1", served=1, language="es")
    raw = _document(conn, item, variant="raw")
    en = _document(conn, item, variant="en")
    conn.execute(
        insert(segments),
        [
            {
                "item_id": item,
                "document_id": raw,
                "seq": 0,
                "start_ms": 0,
                "end_ms": 9000,
                "text": "Lucía: Bienvenidos. Hoy hablamos de senderos.",
            },
            {
                "item_id": item,
                "document_id": raw,
                "seq": 1,
                "start_ms": 9000,
                "end_ms": 20000,
                "text": "\nJavier: Gracias, Lucía. Construir senderos que duran.",
            },
            {
                "item_id": item,
                "document_id": en,
                "seq": 0,
                "start_ms": 0,
                "end_ms": 2000,
                "text": "Lucía: Welcome.",
            },
            {
                "item_id": item,
                "document_id": en,
                "seq": 1,
                "start_ms": 2000,
                "end_ms": 9000,
                "text": " Today we talk about trails.",
            },
            {
                "item_id": item,
                "document_id": en,
                "seq": 2,
                "start_ms": 9000,
                "end_ms": 14000,
                "text": "\nJavier: Thank you, Lucía.",
            },
            {
                "item_id": item,
                "document_id": en,
                "seq": 3,
                "start_ms": 14000,
                "end_ms": 20000,
                "text": " Building trails that last.",
            },
        ],
    )
    return item, raw, en


def test_english_passages_are_the_render_segments_over_the_hits_moment(
    conn: Connection,  # noqa: F811
) -> None:
    from podcast_scraper.db import intents

    item, _raw, _en = _translated_episode(conn)
    english = _item(
        conn, _source(conn, "source:b", title="An English show"), "en1", served=1, language="en"
    )
    out = intents.english_passages(
        conn,
        [
            ("chunk:es:1:src", item, 9000, 20000),
            ("chunk:es:0:src", item, 0, 9000),
            ("chunk:es:u:src", item, None, None),  # untimed: no moment to match
            ("chunk:en:0:src", english, 0, 5000),  # no English render
        ],
    )
    assert out == {
        "chunk:es:1:src": "Javier: Thank you, Lucía. Building trails that last.",
        "chunk:es:0:src": "Lucía: Welcome. Today we talk about trails.",
    }
    conn.rollback()


def test_a_source_layer_hit_shows_the_english_for_its_moment_and_keeps_the_match_language() -> None:
    def fetch(ids: List[str]) -> List[Dict[str, Any]]:
        return [
            _chunk(
                "chunk:es:1:src", item_id=7, text="Gracias, Lucía.", start_ms=9000, end_ms=20000
            ),
            _chunk(
                "chunk:es:2:src", item_id=7, text="Sin traducción.", start_ms=30000, end_ms=31000
            ),
            _chunk("chunk:en:0", item_id=8, text="English analysis text."),
        ]

    asked: List[Any] = []

    def english(wanted: List[Any]) -> Dict[str, str]:
        asked.append(wanted)
        return {"chunk:es:1:src": "Thank you, Lucía."}

    rows = [
        _hit("chunk:es:1:src", index_layer="source", language="es"),
        _hit("chunk:es:2:src", index_layer="source", language="es"),
        _hit("chunk:en:0"),
    ]
    out = corpus_search._hydrate_transcript_hits(rows, fetch, viewer=Viewer.PUBLIC, english=english)
    # Only the source-layer hits are looked up, once, with their item and moment.
    assert asked == [[("chunk:es:1:src", 7, 9000, 20000), ("chunk:es:2:src", 7, 30000, 31000)]]
    shown, untranslated, analysis = out
    assert shown["text"] == "Thank you, Lucía."
    assert shown["metadata"]["language"] == "en"
    assert shown["metadata"]["matched_language"] == "es"
    # No English for that moment: the source text stays, labelled in its own language.
    assert untranslated["text"] == "Sin traducción."
    assert untranslated["metadata"]["language"] == "es"
    assert "matched_language" not in untranslated["metadata"]
    assert analysis["text"] == "English analysis text."
    assert "matched_language" not in analysis["metadata"]


def test_no_source_layer_hit_asks_for_no_english() -> None:
    def english(wanted: List[Any]) -> Dict[str, str]:
        raise AssertionError("asked for English with no source-layer hit")

    out = corpus_search._hydrate_transcript_hits(
        [_hit("chunk:a:0")],
        lambda ids: [_chunk("chunk:a:0")],
        viewer=Viewer.PUBLIC,
        english=english,
    )
    assert out[0]["text"] == "row text"


def _queried(query: str) -> List[Dict[str, Any]]:
    """Two source-layer hits of item 7 under ``query``: one with English for its moment, one
    without; the item's English body says "Lucía", "trails" and "thank", never a Spanish word."""

    def fetch(ids: List[str]) -> List[Dict[str, Any]]:
        return [
            _chunk(
                "chunk:es:1:src",
                item_id=7,
                text="Gracias, Lucía. Construyendo senderos.",
                start_ms=9000,
                end_ms=20000,
            ),
            _chunk(
                "chunk:es:2:src",
                item_id=7,
                text="Lucía, sin traducción.",
                start_ms=None,
                end_ms=None,
            ),
        ]

    def english(wanted: List[Any]) -> Dict[str, str]:
        return {"chunk:es:1:src": "Thank you, Lucía. Building trails."}

    def bodies(items: List[int]) -> Dict[int, str]:
        assert items == [7]
        return {7: "Lucía: Thank you, Lucía. Building trails that last."}

    rows = [
        _hit("chunk:es:1:src", index_layer="source", language="es"),
        _hit("chunk:es:2:src", index_layer="source", language="es"),
    ]
    return corpus_search._hydrate_transcript_hits(
        rows, fetch, viewer=Viewer.PUBLIC, english=english, query=query, english_bodies=bodies
    )


def test_a_query_in_the_source_language_keeps_the_source_passages() -> None:
    """The operator, 2026-12-12: a search in Spanish may show Spanish. "construyendo" is in the hit
    and nowhere in the episode's English, so the query is Spanish."""
    shown, untranslated = _queried("Construyendo senderos")
    assert shown["text"] == "Gracias, Lucía. Construyendo senderos."
    assert shown["metadata"]["language"] == "es"
    assert "matched_language" not in shown["metadata"]
    assert untranslated["text"] == "Lucía, sin traducción."


def test_an_english_query_matching_only_shared_words_gets_the_english() -> None:
    """Every query word the Spanish holds ("Lucía") is in the English too: an English search, so
    the hit shows the English for its moment."""
    shown, *rest = _queried("Lucía trails")
    assert shown["text"] == "Thank you, Lucía. Building trails."
    assert shown["metadata"]["language"] == "en"
    assert shown["metadata"]["matched_language"] == "es"
    # No English for the second hit's moment: an English search never shows the Spanish.
    assert rest == []


def test_with_no_query_a_source_passage_with_no_english_stays() -> None:
    def bodies(items: List[int]) -> Dict[int, str]:
        raise AssertionError("read the English bodies with no query")

    out = corpus_search._hydrate_transcript_hits(
        [_hit("chunk:es:2:src", index_layer="source", language="es")],
        lambda ids: [_chunk("chunk:es:2:src", item_id=7, text="Sin traducción.")],
        viewer=Viewer.PUBLIC,
        english=lambda wanted: {},
        english_bodies=bodies,
    )
    assert out[0]["text"] == "Sin traducción."


def test_the_english_bodies_are_read_once_per_item_and_catalog_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each search with a source-layer hit read those items' whole English transcripts again
    (the fable advisor's review, 2026-12-14): they are kept per item until the catalog token
    moves, and a new search reads only the items it has not read."""
    import contextlib

    from podcast_scraper import perf_cache
    from podcast_scraper.db import engines, intents
    from podcast_scraper.server import catalog_cache

    asked: List[List[int]] = []

    def bodies(_conn: Any, items: List[int]) -> Dict[int, str]:
        asked.append(sorted(items))
        return {i: f"english {i}" for i in items}

    class _Engine:
        def connect(self) -> Any:
            return contextlib.nullcontext(None)

    token = ["t1"]
    monkeypatch.setattr(intents, "english_bodies", bodies)
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: _Engine())
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: token[0])
    perf_cache.clear("search_english_bodies")

    assert corpus_search._english_bodies([1, 2]) == {1: "english 1", 2: "english 2"}
    assert corpus_search._english_bodies([2, 1]) == {1: "english 1", 2: "english 2"}
    assert corpus_search._english_bodies([2, 3]) == {2: "english 2", 3: "english 3"}
    assert asked == [[1, 2], [3]]
    token[0] = "t2"
    corpus_search._english_bodies([1])
    assert asked[-1] == [1]
