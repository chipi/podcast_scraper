"""A written type's part of the rows index build (#2835 WP6b): its passages and topics in tables
of their own, never in the podcast tiers.

A registered type opts in with ``IndexSpec(part=content_types.written_index_part)``. Its served
items (``served``: usable, text kept, not withheld; the audience is the reader's rule) go into:

- ``written``: one row per item title and per paragraph of each document kind the spec names
  (the segments its written shape was cut into), with ``content_type``, when the spec is
  ``searchable``; embeddings kind ``written``, object ``<item>#title`` or ``<item>#<kind>.p<n>``;
- ``written_aux``: one row per (item, KG Topic) in the ``aux`` schema plus ``content_type``,
  whatever ``searchable`` says, since every type's topics get vectors (ADR-185); embeddings
  kind ``written_topic``, object ``<item>#<topic id>``.

Each table holds every written type's rows. A type's part replaces exactly its own rows, so an
item that is no longer served loses them at the next build, and a type no longer registered keeps
them until a reader's gate refuses it (WP6c: a hit is built from the served row of its own type,
so a type no longer registered is no hit). The text is for retrieval only: a hit is built from
the item's metadata and checked at read time (ADR-179). A row whose text is unchanged keeps its
stored vector. An item contributes at most ``MAX_PARAGRAPHS`` paragraphs per kind.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

from podcast_scraper.utils.utc import utc_day, utc_sort_key

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection

logger = logging.getLogger(__name__)

TABLE = "written"
AUX_TABLE = "written_aux"
PASSAGE_KIND = "written"
TOPIC_KIND = "written_topic"
#: Paragraphs per item and document kind: a long document is cut, not indexed whole, so one item
#: cannot fill the table or the build's memory.
MAX_PARAGRAPHS = 400


def passage_key(row: Dict[str, Any]) -> Tuple[str, str]:
    """A passage row's ``embeddings`` key."""
    return PASSAGE_KIND, str(row["id"])


def topic_key(row: Dict[str, Any]) -> Tuple[str, str]:
    """A topic row's ``embeddings`` key: one vector per (item, topic)."""
    return TOPIC_KIND, f"{row['episode_id']}#{row['source_id']}"


def shown_by_type(content_type: str, type_attrs: Any) -> bool:
    """Whether the type's own rule (``ContentType.is_shown``) lets a surface show the item, read
    from its stored ``type_attrs`` with its ``content_type``: the metadata keys a type states are
    what its rows keep there. No rule shows every item."""
    from podcast_scraper.content_types import is_shown

    attrs = type_attrs if isinstance(type_attrs, dict) else {}
    return is_shown({**attrs, "content_type": content_type})


def _served_items(conn: "Connection", content_type: str) -> List[Dict[str, Any]]:
    from sqlalchemy import select

    from podcast_scraper.db.graph import _served
    from podcast_scraper.db.schema import content_items, sources
    from podcast_scraper.db.viewer import Viewer

    found = conn.execute(
        select(
            content_items.c.item_id,
            content_items.c.natural_id,
            content_items.c.title,
            content_items.c.language,
            content_items.c.published_at,
            content_items.c.type_attrs,
            sources.c.natural_id.label("source_natural_id"),
        )
        .join(sources, sources.c.source_id == content_items.c.source_id)
        .where(content_items.c.content_type == content_type, _served(content_items, Viewer.ADMIN))
        .order_by(content_items.c.item_id)
    ).all()
    return [
        dict(r._mapping) for r in found if shown_by_type(content_type, r._mapping["type_attrs"])
    ]


def _paragraphs(
    conn: "Connection", item_ids: Sequence[int], kinds: Sequence[str]
) -> Dict[int, List[Tuple[str, str]]]:
    """``{item_id: [(suffix, text), ...]}``: each kind's served paragraphs, in order, capped."""
    from podcast_scraper.db import intents

    out: Dict[int, List[Tuple[str, str]]] = {}
    for kind in kinds:
        counts: Dict[int, int] = {}
        for start in range(0, len(item_ids), intents.MAX_KEYS):
            chunk = list(item_ids[start : start + intents.MAX_KEYS])
            for segment in intents.item_segments(conn, chunk, kind=kind):
                text = str(segment["text"] or "").strip()
                item = int(segment["item_id"])
                n = counts.get(item, 0)
                if not text or n >= MAX_PARAGRAPHS:
                    continue
                counts[item] = n + 1
                out.setdefault(item, []).append((f"{kind}.p{n}", text))
        capped = [i for i, n in counts.items() if n >= MAX_PARAGRAPHS]
        if capped:
            logger.info(
                "written index: %d item(s) of kind %s capped at %d paragraphs",
                len(capped),
                kind,
                MAX_PARAGRAPHS,
            )
    return out


def written_rows_from_rows(
    conn: "Connection", content_type: str, kinds: Sequence[str], *, searchable: bool
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """The ``written`` and ``written_aux`` rows of ``content_type``'s served items."""
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.search.indexer import kg_topic_embed_text

    items = _served_items(conn, content_type)
    ids = [int(i["item_id"]) for i in items]
    paras = _paragraphs(conn, ids, kinds) if searchable else {}
    arts = kg_artifacts_from_rows(conn, ids)
    passages: List[Dict[str, Any]] = []
    topics: List[Dict[str, Any]] = []
    for item in items:
        natural_id = str(item["natural_id"])
        if searchable:
            title = str(item["title"] or "").strip()
            texts = ([("title", title)] if title else []) + paras.get(int(item["item_id"]), [])
            passages.extend(
                {
                    "id": f"{natural_id}#{suffix}",
                    "item_id": natural_id,
                    "content_type": content_type,
                    "text": text,
                    "language": str(item["language"] or ""),
                    "published_at": utc_sort_key(item["published_at"]),
                }
                for suffix, text in texts
            )
        for node in (arts.get(int(item["item_id"])) or {}).get("nodes") or []:
            if not isinstance(node, dict) or node.get("type") != "Topic":
                continue
            props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
            text = kg_topic_embed_text(props or {})
            topic_id = str(node.get("id") or "")
            if not text or not topic_id:
                continue
            topics.append(
                {
                    "id": f"{TOPIC_KIND}:{natural_id}:{topic_id}",
                    "text": text,
                    "show_id": str(item["source_natural_id"] or ""),
                    "episode_id": natural_id,
                    "doc_type": "kg_topic",
                    "source_tier": "aux",
                    "publish_date": utc_day(item["published_at"]) or "",
                    "source_id": topic_id,
                    "content_type": content_type,
                }
            )
    return passages, topics


def _replace_type_rows(
    lance_dir: Path,
    table_name: str,
    content_type: str,
    rows: List[Dict[str, Any]],
    vectors: Any,
    schema: Any,
) -> None:
    """Replace ``content_type``'s rows in ``table_name`` with ``rows``; create the table when
    there is none. Other types' rows are left as they are."""
    import lancedb  # type: ignore[import-untyped]
    import pyarrow as pa

    from podcast_scraper.search.news_index import _vector_column

    db = lancedb.connect(str(lance_dir))
    present = table_name in db.table_names()
    if rows:
        columns = [
            (
                _vector_column(vectors)
                if field.name == "embedding"
                else pa.array([row[field.name] for row in rows], type=field.type)
            )
            for field in schema
        ]
        data = pa.Table.from_arrays(columns, schema=schema)
    if not present:
        if rows:
            db.create_table(table_name, data=data)
        return
    table = db.open_table(table_name)
    quoted = content_type.replace("'", "''")
    table.delete(f"content_type = '{quoted}'")
    if rows:
        table.add(data)


def _passage_schema(dim: int) -> Any:
    import pyarrow as pa

    return pa.schema(
        [
            ("id", pa.string()),
            ("item_id", pa.string()),
            ("content_type", pa.string()),
            ("text", pa.string()),
            ("language", pa.string()),
            ("published_at", pa.string()),
            ("embedding", pa.list_(pa.float32(), dim)),
        ]
    )


def _topic_schema(dim: int) -> Any:
    import pyarrow as pa

    from podcast_scraper.search.backends.lancedb_backend import _aux_schema

    return _aux_schema(dim).append(pa.field("content_type", pa.string()))


#: Rows per lookup-and-embed batch, as the news build's encode calls.
_BATCH = 2048


def _vectors(run: Any, rows: List[Dict[str, Any]], key: Any) -> Any:
    """Every row's vector as float32 ``(n, dim)``, in row order: its stored vector where the text
    is unchanged (``db.embeddings``), else embedded with no transaction open and stored. The
    build's ``embed`` when it was given one (as the podcast walk), else the configured model."""
    import numpy as np

    from podcast_scraper.db.embeddings import lookup_vectors
    from podcast_scraper.search.two_tier_indexer import _embed_many

    out = None
    for start in range(0, len(rows), _BATCH):
        batch = rows[start : start + _BATCH]
        keys = [key(row) for row in batch]
        texts = [str(row["text"]) for row in batch]
        with run.engine.connect() as conn:
            found = lookup_vectors(
                conn, keys[0][0], run.model_id, [(k[1], t) for k, t in zip(keys, texts)]
            )
        missing = [texts[i] for i in found.missing]
        if missing:
            made = (
                run.embed(missing)
                if run.embed is not None
                else _embed_many(missing, run.model_id, allow_download=run.allow_download)
            )
            with run.engine.begin() as conn:
                part = np.asarray(
                    found.store(conn, [list(map(float, v)) for v in made]), dtype=np.float32
                )
        else:
            part = np.asarray(found.found, dtype=np.float32)
        if out is None:
            out = np.empty((len(rows), part.shape[1]), dtype=np.float32)
        out[start : start + len(part)] = part
    return out


def index_written_items(run: Any) -> None:
    """A written type's part (``content_types.written_index_part``): its rows into ``written``
    and ``written_aux``, its vectors' keys into a full build's live set."""
    from podcast_scraper.content_types import content_type as registered

    ctype = registered(run.content_type)
    spec = ctype.index_spec
    assert spec is not None
    with run.engine.connect() as conn:
        passages, topics = written_rows_from_rows(
            conn, ctype.name, spec.document_kinds, searchable=spec.searchable
        )
    lance = Path(run.lance_path)
    if (passages or topics) and run.backend is None and not lance.exists():
        from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend

        lance.mkdir(parents=True, exist_ok=True)
        LanceDBBackend(str(lance)).write_index_meta(run.model_id)
    # Embed everything before touching a table: a failure keeps the old rows serving.
    p_vectors = _vectors(run, passages, passage_key) if passages else None
    t_vectors = _vectors(run, topics, topic_key) if topics else None
    dim = next(
        (int(v.shape[1]) for v in (p_vectors, t_vectors) if v is not None),
        0,
    )
    if lance.exists():
        _replace_type_rows(lance, TABLE, ctype.name, passages, p_vectors, _passage_schema(dim))
        _keyword_index(lance)
        _replace_type_rows(lance, AUX_TABLE, ctype.name, topics, t_vectors, _topic_schema(dim))
    if passages or topics:
        logger.info(
            "written index: %s: %d passage row(s), %d topic row(s)",
            ctype.name,
            len(passages),
            len(topics),
        )
    if run.live is not None:
        run.live.update(passage_key(row) for row in passages)
        run.live.update(topic_key(row) for row in topics)


def _keyword_index(lance_dir: Path) -> None:
    """The ``written`` table's full-text index over ``text``, rebuilt after a part writes it (the
    news table's, ``news_index.build_news_table``): without it the keyword leg finds nothing."""
    import lancedb

    db = lancedb.connect(str(lance_dir))
    if TABLE not in db.table_names():
        return
    try:
        db.open_table(TABLE).create_fts_index("text", replace=True)
    except Exception as exc:  # noqa: BLE001 - keyword leg degrades to vector-only
        logger.warning("written FTS index not built: %s", exc)


def search_written(
    lance_dir: Path,
    query: str,
    model_id: str,
    content_type: str,
    *,
    top_k: int = 10,
    since: Optional[str] = None,
    passages: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, float]]:
    """``(item natural id, score)`` for the best-matching items of ``content_type``, one per item,
    best first: the news search's reciprocal-rank fusion of a keyword and a vector leg
    (``news_index.search_news``), over ``written`` rows of this type only, so its scores merge
    with the podcast and news hits'. No table: no hits. A hit is not yet a result: the caller
    builds it from the item's served row (WP6c, ADR-179).

    ``passages``, when given, is filled with each returned item's best-ranked paragraph as
    ``<document kind>.p<n>`` (a title match names none): a place to open, never its text."""
    import lancedb

    from podcast_scraper.search.news_index import _DAY, _POOL, _RRF_K
    from podcast_scraper.search.two_tier_indexer import _embed

    db = lancedb.connect(str(lance_dir))
    if TABLE not in db.table_names():
        return []
    if since and not _DAY.fullmatch(since):
        raise ValueError(f"since must be a day, YYYY-MM-DD: {since!r}")
    table = db.open_table(TABLE)
    quoted = content_type.replace("'", "''")
    where = f"content_type = '{quoted}'" + (f" AND published_at >= '{since}'" if since else "")
    legs: List[List[str]] = []
    best: Dict[str, Tuple[Tuple[int, int], str]] = {}

    def _note(found: List[Dict[str, Any]], leg: int) -> None:
        """Each item's best paragraph: the keyword leg's (``leg`` 0), which holds the asked
        words, else the vector leg's."""
        for rank, r in enumerate(found):
            item_id, _, suffix = str(r.get("id") or "").rpartition("#")
            if not item_id or suffix == "title":
                continue
            if item_id not in best or (leg, rank) < best[item_id][0]:
                best[item_id] = ((leg, rank), suffix)

    vector = _embed(query, model_id, allow_download=False)
    rows = (
        table.search(vector, vector_column_name="embedding")
        .where(where, prefilter=True)
        .limit(_POOL)
        .to_list()
    )
    legs.append([str(r.get("item_id") or "") for r in rows])
    _note(rows, 1)
    try:
        rows = (
            table.search(query, query_type="fts")
            .where(where, prefilter=True)
            .limit(_POOL)
            .to_list()
        )
        legs.append([str(r.get("item_id") or "") for r in rows])
        _note(rows, 0)
    except Exception as exc:  # noqa: BLE001 - no FTS index: vector only
        logger.warning("written keyword search failed, vector results only: %s", exc)
    scores: Dict[str, float] = {}
    for leg in legs:
        seen: set = set()
        rank = 0
        for item_id in leg:
            if not item_id or item_id in seen:
                continue
            seen.add(item_id)
            rank += 1
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (_RRF_K + rank)
    ordered = sorted(scores, key=lambda i: (-scores[i], i))
    if passages is not None:
        passages.update({i: best[i][1] for i in ordered[:top_k] if i in best})
    return [(i, scores[i]) for i in ordered[:top_k]]
