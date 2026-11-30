"""0055 — the vectors already in the LanceDB index, as ``embeddings`` rows (a migration on rows).

The index is built from rows (nf-w-public-search) and takes every vector through
``db.embeddings.get_or_embed``, so its first build on a corpus indexed by the file build would
embed every text again. This seeds ``embeddings`` from the index that build left (database's
option (b), 2026-11-29), so that first build embeds only what changed.

For each served podcast item, the item's documents are made from rows as the build makes them
(``rows_source.item_docs_from_rows``) and keyed as the build keys them
(``two_tier_rows.embedding_key``). A document's vector is taken from the index row with its id only
when that row's text is the document's text: a vector is valid for the text it was made from, and
any other document is left for the build to embed. The model is the index's own
(``index_meta.json`` ``embedding_model``). A key already stored is skipped and counted, never
written over (``Rows.insert`` refuses an existing key, and ``get_or_embed`` may have written it).

The index directory is ``upgrade run --database --search-index PATH`` (``ctx.options``); the run
is refused without it. Receipts are the ``embeddings`` projection (``rows.PROJECTED_RECEIPTS``), so
the undo deletes a seeded row only while it still holds that text hash.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from sqlalchemy import and_, func, select
from sqlalchemy.engine import Connection

from ...db.embeddings import text_hash
from ...db.schema import content_items, embeddings
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0055_seed_embeddings_from_lance"
PODCAST = "podcast_episode"
_COLUMNS = ("id", "text", "embedding")

Key = Tuple[str, str]


def _index_rows(backend: Any, item: str, tiers: Set[str]) -> Dict[str, Tuple[str, List[float]]]:
    found: Dict[str, Tuple[str, List[float]]] = {}
    for tier in sorted(tiers):
        for row in backend.episode_rows(tier, item, _COLUMNS):
            vector = row.get("embedding")
            if vector is not None and len(vector):
                found[str(row["id"])] = (str(row.get("text") or ""), [float(x) for x in vector])
    return found


def _stored(conn: Any, model: str, keys: Set[Key]) -> Set[Key]:
    if not keys:
        return set()
    by_kind: Dict[str, Set[str]] = {}
    for kind, object_id in keys:
        by_kind.setdefault(kind, set()).add(object_id)
    stored: Set[Key] = set()
    for kind, ids in sorted(by_kind.items()):
        for object_id in conn.execute(
            select(embeddings.c.object_id).where(
                and_(
                    embeddings.c.kind == kind,
                    embeddings.c.model == model,
                    embeddings.c.object_id.in_(sorted(ids)),
                )
            )
        ).scalars():
            stored.add((kind, str(object_id)))
    return stored


@dataclass
class _ItemDocs:
    """One served item's documents as the build keys them: the first document of each key."""

    item_id: int
    natural_id: str
    wanted: Dict[Key, Tuple[str, str]]
    tiers: Set[str]
    no_vector_kind: int
    duplicate_key: int


def _served_item_docs(conn: Any) -> Iterator[_ItemDocs]:
    """Every served podcast item's documents, made from rows as the build makes them
    (``rows_source.item_docs_from_rows``) and keyed as it keys them (``embedding_key``)."""
    from ...search.rows_source import item_docs_from_rows
    from ...search.two_tier_indexer import DEFAULT_OVERLAP_TOKENS, DEFAULT_TARGET_TOKENS
    from ...search.two_tier_rows import embedding_key, logical_tier

    items = conn.execute(
        select(content_items.c.item_id, content_items.c.natural_id)
        .where(and_(content_items.c.content_type == PODCAST, content_items.c.served > 0))
        .order_by(content_items.c.item_id)
    ).all()
    for item_id, natural_id in items:
        docs = item_docs_from_rows(
            conn,
            int(item_id),
            target_tokens=DEFAULT_TARGET_TOKENS,
            overlap_tokens=DEFAULT_OVERLAP_TOKENS,
        )
        item = _ItemDocs(int(item_id), str(natural_id), {}, set(), 0, 0)
        for doc_id, text, doc_meta in docs:
            key = embedding_key(doc_id, doc_meta, item.natural_id)
            if key is None:
                item.no_vector_kind += 1
                continue
            if key in item.wanted:
                item.duplicate_key += 1
                continue
            item.wanted[key] = (doc_id, text)
            # The English transcript tier (``segment``) holds the vectors.
            item.tiers.add(logical_tier(doc_meta.get("doc_type")))
        yield item


class SeedEmbeddingsFromLanceMigration(RowMigration):
    """The 0055 seed: ``embeddings`` rows from the vectors a LanceDB index holds."""

    id = MIGRATION_ID
    # One above 0054's 2.8.4 (an installed extension's): the registry's versions never decrease.
    to_version = "2.8.5"
    description = "Seed corpus.embeddings from the vectors the LanceDB index already holds"

    def __init__(self) -> None:
        #: What the apply seeded, for :meth:`verify_rows` in the same transaction: each key's text
        #: hash, the model and dims, and the table's row count before.
        self._seeded: Dict[Key, str] = {}
        self._model = ""
        self._dims: Optional[int] = None
        self._before = 0

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Seed every served item's vectors whose index text is the document's text, and count
        the rest (``ctx.options["search_index"]`` names the index; refused without it)."""
        from ...search.backends.lancedb_backend import LanceDBBackend
        from ...search.two_tier_rows import missing_insight_rows_hook

        path = ctx.options.get("search_index")
        if not path:
            raise RowsRefused(f"{self.id}: give the LanceDB index with --search-index PATH")
        backend = LanceDBBackend(str(Path(path)))
        meta = backend.read_index_meta() or {}
        model = meta.get("embedding_model")
        if not model:
            raise RowsRefused(f"{self.id}: {path} has no index_meta.json embedding_model")
        dims = meta.get("embed_dim")
        if isinstance(dims, bool) or not isinstance(dims, int):
            raise RowsRefused(f"{self.id}: {path} has no integer index_meta.json embed_dim")
        # Without the hook the documents hold no insight or quote, so their vectors would be left
        # for the build without a word (database's first gate run, 2026-11-29).
        why = missing_insight_rows_hook(ctx.conn)
        if why is not None:
            raise RowsRefused(f"{self.id}: {why}")
        counts = {
            "seeded": 0,
            "stored_already": 0,
            "text_differs": 0,
            "not_in_index": 0,
            "no_vector_kind": 0,
            "duplicate_key": 0,
        }

        def _count(name: str, kind: str) -> None:
            counts[name] += 1
            counts[f"{name}: {kind}"] = counts.get(f"{name}: {kind}", 0) + 1

        self._seeded, self._model = {}, str(model)
        self._dims = int(dims)
        self._before = int(
            ctx.conn.execute(select(func.count()).select_from(embeddings)).scalar_one()
        )
        n_items = 0
        for item in _served_item_docs(ctx.conn):
            n_items += 1
            counts["no_vector_kind"] += item.no_vector_kind
            counts["duplicate_key"] += item.duplicate_key
            if not item.wanted:
                continue
            indexed = _index_rows(backend, item.natural_id, item.tiers)
            stored = _stored(ctx.conn, str(model), set(item.wanted))
            for (kind, object_id), (doc_id, text) in sorted(item.wanted.items()):
                if (kind, object_id) in stored:
                    _count("stored_already", kind)
                    continue
                hit = indexed.get(doc_id)
                if hit is None:
                    _count("not_in_index", kind)
                    continue
                if hit[0] != text:
                    _count("text_differs", kind)
                    continue
                vector = hit[1]
                if len(vector) != self._dims:
                    raise RowsRefused(
                        f"{self.id}: {doc_id} has {len(vector)} dims, the index says {self._dims}"
                    )
                ctx.rows.insert(
                    "embeddings",
                    {
                        "kind": kind,
                        "object_id": object_id,
                        "model": str(model),
                        "text_hash": text_hash(text),
                        "dims": len(vector),
                        "vector": vector,
                    },
                    # The plan is per item, not per row (725,210 rows, 125 MB of plan on prod).
                    item=item.item_id,
                )
                self._seeded[(kind, object_id)] = text_hash(text)
                _count("seeded", kind)
        # An index of another corpus is valid and matches nothing; applied, it would block the
        # real run as "applied already" (fable review, 2026-11-30). A key stored already is a
        # match: a full table with a few items the index lacks is this corpus (database's rule).
        walked = sum(
            counts[k] for k in ("seeded", "stored_already", "text_differs", "not_in_index")
        )
        if walked and not counts["seeded"] + counts["stored_already"]:
            raise RowsRefused(
                f"{self.id}: {path} matched none of {walked} key(s) "
                f"({counts['not_in_index']} not in the index, {counts['text_differs']} of "
                "another text): is it this corpus's index?"
            )
        return RowResult(
            message=f"seeded {counts['seeded']} vector(s) of {n_items} item(s) from {path}",
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction (database's ask, 2026-11-29):

        - ``embeddings`` holds its rows from before plus one per seeded key;
        - each seeded row's key is a document the build makes now, derived again from rows, and
          its ``text_hash`` is that document's text's (a vector is valid only for its text);
        - each seeded row has the index's model and ``embed_dim``.
        """
        after = int(conn.execute(select(func.count()).select_from(embeddings)).scalar_one())
        if after != self._before + len(self._seeded):
            return False, f"{after} embeddings rows, {self._before} + {len(self._seeded)} expected"
        if not self._seeded:
            return True, "nothing seeded"
        expected: Dict[Key, str] = {}
        for item in _served_item_docs(conn):
            for key, (_doc_id, text) in item.wanted.items():
                expected[key] = text_hash(text)
        stored = {
            (str(kind), str(object_id)): (str(hashed), int(dims))
            for kind, object_id, hashed, dims in conn.execute(
                select(
                    embeddings.c.kind,
                    embeddings.c.object_id,
                    embeddings.c.text_hash,
                    embeddings.c.dims,
                ).where(embeddings.c.model == self._model)
            )
        }
        missing = [k for k in self._seeded if k not in stored]
        no_document = [k for k in self._seeded if k not in expected]
        other_text = [k for k in self._seeded if k in stored and stored[k][0] != expected.get(k)]
        other_dims = [k for k in self._seeded if k in stored and stored[k][1] != self._dims]
        bad = {
            "missing": missing,
            "no document": no_document,
            "another text": other_text,
            "other dims": other_dims,
        }
        if any(bad.values()):
            return False, "; ".join(
                f"{len(ks)} {name} (e.g. {ks[:3]})" for name, ks in bad.items() if ks
            )
        return True, (
            f"{len(self._seeded)} seeded rows present, each a document the build makes, with its "
            f"text's hash, model {self._model} and {self._dims} dims"
        )
