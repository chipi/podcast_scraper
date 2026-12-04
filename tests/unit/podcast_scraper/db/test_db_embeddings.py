"""``db.embeddings``: every vector on ``embeddings`` rows, a stored text never embedded again."""

from __future__ import annotations

from typing import List, Sequence

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper.db.embeddings import (
    delete_embeddings,
    get_or_embed,
    lookup_vectors,
    stored_vectors,
    text_hash,
)
from podcast_scraper.db.schema import embeddings
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

MODEL = "sentence-transformers/all-MiniLM-L6-v2@test"


class _Embedder:
    """A fake model: one call per batch, each text's vector derived from its length."""

    def __init__(self) -> None:
        self.calls: List[List[str]] = []

    def __call__(self, texts: List[str]) -> Sequence[Sequence[float]]:
        self.calls.append(list(texts))
        return [[float(len(t)), 0.5, -1.0] for t in texts]


def _stored(conn: Connection) -> list[tuple[str, str, str, int]]:  # noqa: F811
    return [
        tuple(r)
        for r in conn.execute(
            select(
                embeddings.c.kind, embeddings.c.object_id, embeddings.c.text_hash, embeddings.c.dims
            ).order_by(embeddings.c.kind, embeddings.c.object_id)
        )
    ]


def test_a_stored_text_is_reused_and_only_a_changed_or_new_text_is_embedded(
    conn: Connection,  # noqa: F811
) -> None:
    """The operator, 2026-11-28: an unchanged text is never embedded again. One ``embed`` call per
    batch, for the texts with no row or another ``text_hash``; the vectors come back in order."""
    embed = _Embedder()
    first = get_or_embed(conn, "transcript", MODEL, [("c:1", "one"), ("c:2", "three")], embed)
    assert first == [[3.0, 0.5, -1.0], [5.0, 0.5, -1.0]]
    assert embed.calls == [["one", "three"]]
    assert _stored(conn) == [
        ("transcript", "c:1", text_hash("one"), 3),
        ("transcript", "c:2", text_hash("three"), 3),
    ]
    again = get_or_embed(
        conn,
        "transcript",
        MODEL,
        [("c:2", "three"), ("c:1", "eleven"), ("c:3", "four")],
        embed,
    )
    assert again == [[5.0, 0.5, -1.0], [6.0, 0.5, -1.0], [4.0, 0.5, -1.0]]
    assert embed.calls[1:] == [["eleven", "four"]]
    assert _stored(conn) == [
        ("transcript", "c:1", text_hash("eleven"), 3),
        ("transcript", "c:2", text_hash("three"), 3),
        ("transcript", "c:3", text_hash("four"), 3),
    ]
    assert get_or_embed(conn, "transcript", MODEL, [("c:3", "four")], embed) == [[4.0, 0.5, -1.0]]
    assert len(embed.calls) == 2
    conn.rollback()


def test_the_key_is_kind_object_and_model(conn: Connection) -> None:  # noqa: F811
    """The same object id of another kind, or under another model, is another row."""
    embed = _Embedder()
    get_or_embed(conn, "kg_topic", MODEL, [("item#topic:ai", "AI")], embed)
    get_or_embed(conn, "kg_entity", MODEL, [("item#topic:ai", "AI")], embed)
    get_or_embed(conn, "kg_topic", MODEL + "-v2", [("item#topic:ai", "AI")], embed)
    assert len(embed.calls) == 3
    assert conn.execute(
        select(embeddings.c.model).order_by(embeddings.c.model)
    ).scalars().all() == [
        MODEL,
        MODEL,
        MODEL + "-v2",
    ]
    conn.rollback()


def test_a_bad_batch_writes_nothing(conn: Connection) -> None:  # noqa: F811
    """An object id twice, or an embedder that returns the wrong count, an empty vector or mixed
    lengths, raises before any row is written."""
    with pytest.raises(ValueError, match="twice"):
        get_or_embed(conn, "quote", MODEL, [("q:1", "a"), ("q:1", "b")], _Embedder())
    bad_batches: List[List[List[float]]] = [[[1.0]], [[], []], [[1.0], [1.0, 2.0]]]
    for bad in bad_batches:

        def returns(_texts: List[str], batch: List[List[float]] = bad) -> List[List[float]]:
            return batch

        with pytest.raises(ValueError):
            get_or_embed(conn, "quote", MODEL, [("q:1", "a"), ("q:2", "b")], returns)
    assert _stored(conn) == []
    assert get_or_embed(conn, "quote", MODEL, [], _Embedder()) == []
    conn.rollback()


def test_delete_embeddings_removes_only_the_named_objects(conn: Connection) -> None:  # noqa: F811
    embed = _Embedder()
    get_or_embed(conn, "summary", MODEL, [("i#b0", "x"), ("i#b1", "y")], embed)
    get_or_embed(conn, "summary", MODEL + "-v2", [("i#b0", "x")], embed)
    assert delete_embeddings(conn, "summary", ["i#b0"], model=MODEL) == 1
    assert [r[1] for r in _stored(conn)] == ["i#b0", "i#b1"]
    assert delete_embeddings(conn, "summary", ["i#b0", "i#b1", "i#gone"]) == 2
    assert _stored(conn) == []
    conn.rollback()


def test_the_three_steps_read_embed_with_no_connection_and_write(
    conn: Connection,  # noqa: F811
) -> None:
    """Database's review R14: ``lookup_vectors`` reads, ``Lookup.embed`` runs the model with no
    connection, ``Lookup.store`` writes; a row another writer put on the key since is written
    over, not refused."""
    embed = _Embedder()
    get_or_embed(conn, "quote", MODEL, [("q:1", "one")], embed)
    found = lookup_vectors(conn, "quote", MODEL, [("q:1", "one"), ("q:2", "three")])
    assert (found.missing, found.found[0]) == ([1], [3.0, 0.5, -1.0])
    made = found.embed(embed)
    assert embed.calls[-1] == ["three"]
    get_or_embed(conn, "quote", MODEL, [("q:2", "three, by another writer")], embed)
    assert found.store(conn, made) == [[3.0, 0.5, -1.0], [5.0, 0.5, -1.0]]
    assert _stored(conn) == [
        ("quote", "q:1", text_hash("one"), 3),
        ("quote", "q:2", text_hash("three"), 3),
    ]
    stored = lookup_vectors(conn, "quote", MODEL, [("q:1", "one"), ("q:2", "three")])
    calls = len(embed.calls)
    assert (stored.missing, stored.embed(embed), len(embed.calls)) == ([], [], calls)
    conn.rollback()


def test_stored_vectors_are_the_rows_whose_text_is_unchanged_and_nothing_is_written(
    conn: Connection,  # noqa: F811
) -> None:
    """Common's insight clusters build (database's review R15) reads the vectors the index build
    stored and embeds only the rest itself: a row of the same kind, object and model whose
    ``text_hash`` is the text's is returned; a changed text, a missing row, another kind or
    another model is left out, and no row is written."""
    get_or_embed(conn, "insight", MODEL, [("i:1", "one"), ("i:2", "two")], _Embedder())
    get_or_embed(conn, "quote", MODEL, [("i:3", "three")], _Embedder())
    before = _stored(conn)
    found = stored_vectors(
        conn,
        "insight",
        MODEL,
        [("i:1", "one"), ("i:2", "changed"), ("i:3", "three"), ("i:4", "four")],
    )
    assert found == {"i:1": [3.0, 0.5, -1.0]}
    assert stored_vectors(conn, "insight", MODEL + "-v2", [("i:1", "one")]) == {}
    assert stored_vectors(conn, "insight", MODEL, []) == {}
    assert _stored(conn) == before
    conn.rollback()
