"""Every vector the corpus keeps, on ``embeddings`` rows (tracker nf-embeddings, corpus_0007).

The operator's rule (2026-11-28): every vector lives in this table, so a rebuild of the search
index, or an enricher that needs a vector, never embeds a text it has embedded before. One row per
``(kind, object_id, model)``; database's verdicts (``no-files-verdicts.md``) say which
``object_id`` each kind takes. ``model`` is the full model id with its version.

:func:`get_or_embed` is the one writer: every caller (the index build, Common's enrichers) goes
through it, or through its three steps (:func:`lookup_vectors`, :meth:`Lookup.embed`,
:meth:`Lookup.store`) when the model must run outside a transaction. :func:`stored_vectors` only
reads, for a caller that uses another writer's vectors. A stored row is reused when its
``text_hash`` (:func:`text_hash`, the sha256 of the exact text) matches; every other text is
embedded in one call and upserted on the key.
:func:`delete_embeddings` removes the vectors of objects that no longer exist.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import embeddings

#: How many object ids one statement names.
CHUNK = 1000

Embed = Callable[[List[str]], Sequence[Sequence[float]]]


def text_hash(text: str) -> str:
    """The ``text_hash`` of ``text``: the sha256 hex of its UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chunks(values: Sequence[str]) -> List[Sequence[str]]:
    return [values[i : i + CHUNK] for i in range(0, len(values), CHUNK)]


@dataclass
class Lookup:
    """What :func:`lookup_vectors` found for one kind and model: the stored vectors, in the order of
    ``pairs``, with ``None`` where a text has no row of its ``text_hash``."""

    kind: str
    model: str
    pairs: Sequence[Tuple[str, str]]
    hashes: List[str]
    found: List[Optional[List[float]]]

    @property
    def missing(self) -> List[int]:
        """The positions in ``pairs`` that must be embedded."""
        return [i for i, vector in enumerate(self.found) if vector is None]

    def embed(self, embed: Embed) -> List[List[float]]:
        """The vectors of the missing texts from one ``embed`` call (none when nothing is missing),
        checked: the right number, none empty, one length. Needs no connection, so the caller runs
        the model with no transaction open (database's review R14, 2026-12-03)."""
        missing = self.missing
        if not missing:
            return []
        made = [list(map(float, v)) for v in embed([self.pairs[i][1] for i in missing])]
        if len(made) != len(missing):
            raise ValueError(f"embed returned {len(made)} vectors for {len(missing)} texts")
        dims = {len(v) for v in made}
        if 0 in dims or len(dims) != 1:
            raise ValueError(f"embed returned vectors of lengths {sorted(dims)}")
        return made

    def store(self, conn: Connection, made: Sequence[List[float]]) -> List[List[float]]:
        """Upsert ``made`` (from :meth:`embed`) on the key and return every vector in the order of
        ``pairs``. The upsert on ``embeddings_pkey`` is what lets a concurrent writer of the same
        key pass: neither fails, the last one's text and vector stay."""
        missing = self.missing
        if len(made) != len(missing):
            raise ValueError(f"{len(made)} vectors for {len(missing)} missing texts")
        out = list(self.found)
        rows = []
        for i, vector in zip(missing, made):
            out[i] = vector
            rows.append(
                {
                    "kind": self.kind,
                    "object_id": self.pairs[i][0],
                    "model": self.model,
                    "text_hash": self.hashes[i],
                    "dims": len(vector),
                    "vector": vector,
                }
            )
        if rows:
            statement = insert(embeddings)
            conn.execute(
                statement.on_conflict_do_update(
                    constraint="embeddings_pkey",
                    set_={
                        "text_hash": statement.excluded.text_hash,
                        "dims": statement.excluded.dims,
                        "vector": statement.excluded.vector,
                        "created_at": func.now(),
                    },
                ),
                rows,
            )
        return [vector for vector in out if vector is not None]


def stored_vectors(
    conn: Connection, kind: str, model: str, pairs: Sequence[Tuple[str, str]]
) -> Dict[str, List[float]]:
    """The stored vector of each ``(object_id, text)`` in ``pairs`` whose row (same kind, object
    and model) has the text's ``text_hash``, by object id. A text with no row or a changed text is
    left out. Reads only: a caller that does not own ``kind``'s rows embeds the rest itself."""
    wanted = {object_id: text_hash(text) for object_id, text in pairs}
    found: Dict[str, List[float]] = {}
    for chunk in _chunks(list(wanted)):
        for object_id, stored_hash, vector in conn.execute(
            select(embeddings.c.object_id, embeddings.c.text_hash, embeddings.c.vector).where(
                embeddings.c.kind == kind,
                embeddings.c.model == model,
                embeddings.c.object_id.in_(list(chunk)),
            )
        ):
            if stored_hash == wanted[object_id]:
                found[object_id] = list(vector)
    return found


def lookup_vectors(
    conn: Connection, kind: str, model: str, pairs: Sequence[Tuple[str, str]]
) -> Lookup:
    """The stored vector of each ``(object_id, text)`` whose row of this kind and model has the
    text's ``text_hash`` (:func:`stored_vectors`). An object id given twice raises
    :class:`ValueError`."""
    ids = [object_id for object_id, _ in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"an object id is given twice for kind {kind}")
    stored = stored_vectors(conn, kind, model, pairs)
    hashes = [text_hash(text) for _, text in pairs]
    found: List[Optional[List[float]]] = [stored.get(object_id) for object_id, _ in pairs]
    return Lookup(kind, model, pairs, hashes, found)


def get_or_embed(
    conn: Connection,
    kind: str,
    model: str,
    pairs: Sequence[Tuple[str, str]],
    embed: Embed,
) -> List[List[float]]:
    """The vector of each ``(object_id, text)`` in ``pairs``, in their order.

    A stored row of the same kind, object and model whose ``text_hash`` is the text's is reused.
    The rest are embedded with one ``embed(texts)`` call and upserted, in the caller's
    transaction. ``embed`` is not called when every text is stored. An object id given twice, or
    an ``embed`` that returns the wrong number of vectors, an empty one, or vectors of different
    lengths, raises :class:`ValueError` before anything is written.

    It runs the model on ``conn``: a caller that holds a transaction open uses
    :func:`lookup_vectors`, :meth:`Lookup.embed` and :meth:`Lookup.store` instead."""
    found = lookup_vectors(conn, kind, model, pairs)
    return found.store(conn, found.embed(embed))


def delete_embeddings(
    conn: Connection, kind: str, object_ids: Collection[str], model: Optional[str] = None
) -> int:
    """Delete the vectors of these objects of ``kind`` (of every model, or of ``model``); returns
    how many rows went."""
    removed = 0
    for chunk in _chunks(sorted(set(object_ids))):
        conditions = [embeddings.c.kind == kind, embeddings.c.object_id.in_(list(chunk))]
        if model is not None:
            conditions.append(embeddings.c.model == model)
        removed += conn.execute(delete(embeddings).where(*conditions)).rowcount or 0
    return removed
