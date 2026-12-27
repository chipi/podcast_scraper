"""News rows in the search index: one table of their own (News 1.0, RFC-134 §9).

The ``news`` table sits in the corpus's LanceDB directory beside the podcast tables but outside
the backend's tier map (``LanceDBBackend.TABLES``), so no podcast search, reindex sweep or tier
list can reach it: podcast search cannot return news. It is rebuilt whole at the end of each index
build and dropped by itself. The rows build embeds only what changed: each row's vector is kept on
``embeddings`` (kind ``news``; a topic row's ``kg_topic``), as every podcast row's is.

A row is one paragraph of an item's body. The chunk text is stored for retrieval only (keyword
and vector), never served: :func:`search_news` returns item ids and scores, and the route builds
each hit from the item's metadata (:func:`podcast_scraper.news_items.served_item`), so the
never-served rule (RFC-134 §10, ADR-179) holds at the response layer.

Indexed: every item a surface may show (``serveable`` not ``none``, not marked ``unusable``) whose
``mineable`` is not ``false``: its title as one row, and its body paragraphs when ``text_status`` is
``full``. A teaser or a video's text is never chunked as if it were the whole item (the news item
contract), so such an item is found by its title only.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

from podcast_scraper.news_items import current_copies, F_TEXT_STATUS, is_shown
from podcast_scraper.utils.utc import utc_day, utc_sort_key

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection, Engine

logger = logging.getLogger(__name__)

TABLE = "news"
#: KG topic rows for news items (theme and storyline building), the ``aux`` schema.
AUX_TABLE = "news_aux"
_RRF_K = 60
#: ``since`` as the search route takes it: a day, compared as text against ``published_at``.
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
#: Each signal's candidate pool, before collapsing to one hit per item.
_POOL = 50


def _body_paragraphs(meta_path: Path) -> List[str]:
    """The item's body (``transcripts/<stem>.txt`` beside its run's ``metadata/``) split into
    paragraphs at blank lines (ontology v3, untimed documents)."""
    stem = meta_path.name[: -len(".metadata.json")]
    body = meta_path.parent.parent / "transcripts" / f"{stem}.txt"
    if not body.is_file():
        return []
    text = body.read_text(encoding="utf-8")
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def indexable(doc: Dict[str, Any]) -> bool:
    """Whether an item goes into the index: one a surface may show and the source lets us mine.
    Rows are for retrieval only: a hit never carries their text."""
    return is_shown(doc) and doc.get("mineable") is not False


def _whole_text(doc: Dict[str, Any]) -> bool:
    """Whether the stored body is the whole article. A ``teaser`` or ``video`` body is never chunked
    as if whole (news-item-1.0, ``text_status``)."""
    raw = doc.get("news_article")
    own: Dict[str, Any] = raw if isinstance(raw, dict) else {}
    return own.get(F_TEXT_STATUS) == "full"


def _item_rows(doc: Dict[str, Any], paras: List[str], relative_path: str) -> List[Dict[str, Any]]:
    """One indexable item's rows: its title, then one row per body paragraph."""
    item_id = str(doc.get("item_id") or "")
    title = str(doc.get("title") or "").strip()
    texts = ([("title", title)] if title else []) + [
        (f"p{n}", para) for n, para in enumerate(paras)
    ]
    return [
        {
            "id": f"{item_id}#{suffix}",
            "item_id": item_id,
            "text": text,
            "language": str(doc.get("language") or ""),
            # UTC with Z, so the `since` filter (text) compares UTC days.
            "published_at": utc_sort_key(doc.get("published_at")),
            "metadata_relative_path": relative_path,
        }
        for suffix, text in texts
    ]


def news_rows(corpus_root: Path) -> List[Dict[str, Any]]:
    """For every indexable news item, a row holding its title, then, for a whole text only, one
    row per body paragraph (no embeddings yet). The title row finds an item whose body never
    repeats its title, and is the only row of a teaser or a video item."""
    rows: List[Dict[str, Any]] = []
    for f in current_copies(corpus_root).values():
        doc = dict(f.doc)
        if not indexable(doc):
            continue
        paras = _body_paragraphs(f.path) if _whole_text(doc) else []
        rows.extend(_item_rows(doc, paras, f.relative_path))
    return rows


def _topic_rows(doc: Dict[str, Any], art: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One item's ``kg_topic`` rows from its KG artifact's Topic nodes."""
    from podcast_scraper.search.indexer import kg_topic_embed_text

    item_id = str(doc.get("item_id") or "")
    published = utc_day(doc.get("published_at")) or ""
    rows: List[Dict[str, Any]] = []
    for node in art.get("nodes") or []:
        if not isinstance(node, dict) or node.get("type") != "Topic":
            continue
        raw_props = node.get("properties")
        props: Dict[str, Any] = raw_props if isinstance(raw_props, dict) else {}
        text = kg_topic_embed_text(props)
        topic_id = str(node.get("id") or "")
        if not text or not topic_id:
            continue
        rows.append(
            {
                "id": f"kg_topic:{item_id}:{topic_id}",
                "text": text,
                "show_id": str(doc.get("source_id") or ""),
                "episode_id": item_id,
                "doc_type": "kg_topic",
                "source_tier": "aux",
                "publish_date": published,
                "source_id": topic_id,
            }
        )
    return rows


def news_topic_rows(corpus_root: Path) -> List[Dict[str, Any]]:
    """One ``kg_topic`` row per (news item, KG Topic), the podcast rows' shape in the ``aux``
    schema: ``episode_id`` holds the item id, ``show_id`` the news source id, ``source_id`` the
    topic id.
    Every item a surface may show (its current copy, :func:`current_copies`) whose ``mineable``
    is not false. A withheld or unusable item's topics are left out at the source: the theme
    builder copies a news-only topic's label into the theme file whatever its items' rights, so a
    later reader of that file could otherwise show it (the database session, 2026-11-19)."""
    latest = {
        item_id: f for item_id, f in current_copies(corpus_root).items() if indexable(dict(f.doc))
    }
    rows: List[Dict[str, Any]] = []
    for _item_id, f in sorted(latest.items()):
        kg_path = f.path.with_name(f.path.name.replace(".metadata.json", ".kg.json"))
        if not kg_path.is_file():
            continue
        try:
            art = json.loads(kg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows.extend(_topic_rows(dict(f.doc), art if isinstance(art, dict) else {}))
    return rows


def news_index_rows_from_rows(
    conn: "Connection", spec: Any = None
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """:func:`news_rows` and :func:`news_topic_rows` from the corpus rows, with no corpus dir:
    the served news items (``intents.served_news_items``, rebuilt as their metadata by
    ``news_items.doc_from_row``), a whole text's paragraphs (its article's segments, one a
    paragraph: ``document_cut.paragraph_cuts``, which cuts every 11-29 snapshot body as the file
    split does) and their KG Topic nodes (``kg_nodes_from_rows``, the Topic kind alone). Through
    the same row builders, so the ids are the file build's; ``metadata_relative_path`` is empty, as
    on every surface served from rows.

    ``spec`` is news's ``IndexSpec`` (#2835); ``None`` is the one news declares. Not
    ``searchable``: no news row, so no hit; its paragraphs are read from its declared kinds'
    segments only. The topics are its items' whatever it says (ADR-185)."""
    from podcast_scraper.db import intents
    from podcast_scraper.db.artifacts_from_rows import kg_nodes_from_rows
    from podcast_scraper.db.importers.corpus_documents import ARTICLE
    from podcast_scraper.db.viewer import Viewer
    from podcast_scraper.news_items import doc_from_row

    served = [
        (int(r["item_id"]), doc_from_row(r))
        for r in intents.served_news_items(conn, viewer=Viewer.ADMIN)
    ]
    searchable = True if spec is None else spec.searchable
    kinds = (ARTICLE,) if spec is None else tuple(spec.document_kinds)
    indexed = [(row_id, doc) for row_id, doc in served if indexable(doc)]
    whole = [row_id for row_id, doc in indexed if _whole_text(doc)] if searchable else []
    paras: Dict[int, List[str]] = {}
    for kind in kinds:
        for start in range(0, len(whole), intents.MAX_KEYS):
            chunk = whole[start : start + intents.MAX_KEYS]
            for segment in intents.item_segments(conn, chunk, kind=kind):
                text = str(segment["text"] or "").strip()
                if text:
                    paras.setdefault(int(segment["item_id"]), []).append(text)
    topic_nodes = kg_nodes_from_rows(conn, [row_id for row_id, _doc in indexed], ["topic"])
    news: List[Dict[str, Any]] = []
    topics: List[Dict[str, Any]] = []
    for row_id, doc in indexed:
        if searchable:
            news.extend(_item_rows(doc, paras.get(row_id, []), ""))
        topics.extend(_topic_rows(doc, {"nodes": topic_nodes.get(row_id, [])}))
    return news, topics


#: Rows per encode call in the news tables' build, and the model's batch inside that call. One call
#: per row kept a Python float list per row (about 12 KB, against 1.5 KB as float32): a 3.5 GiB peak
#: for 113,223 rows on rhx (2026-12-22). Paragraph lengths vary widely (mean 195 characters, max
#: 4,393), so the encoder's default batch of 64 pads most rows to a long one: on 2,048 paragraphs,
#: one thread, 64 took 51 s against 34 s per row; 1,024 rows a call at batch 16 took 25 s.
EMBED_BATCH = 1024
ENCODE_BATCH = 16
#: Rows per Arrow batch handed to Lance's create_table. Handed the news table's 113,223 rows as one
#: table, it raised the process's high-water RSS by 400 MiB; as a reader of 1,024-row batches, by
#: 156 MiB (synthetic rows of rhx's shape, lancedb 0.41.0, 2026-12-27). Still one call a table.
WRITE_BATCH = 1024


def index_news_items(run: Any) -> None:
    """News's part of the rows index build (``content_types.IndexSpec.part``, #2835): its
    paragraph and topic rows into the news tables, beside the index the podcast walk opened (a
    news-only corpus gets the index directory here). On a full build its rows' vectors join the
    live set, so the sweep, which owns ``news`` and ``kg_topic``, keeps them."""
    # Through the rows build's module, where the news build has always been called from.
    from podcast_scraper.search import two_tier_rows

    with run.engine.connect() as conn:
        news, topics = news_index_rows_from_rows(
            conn, two_tier_rows.index_spec_of(run.content_type)
        )
    two_tier_rows._build_news_rows(
        run.backend,
        run.lance_path,
        news,
        topics,
        run.model_id,
        run.allow_download,
        engine=run.engine,
    )
    if run.live is not None:
        run.live.update(news_key(row) for row in news)
        run.live.update(topic_key(row) for row in topics)


def news_key(row: Dict[str, Any]) -> Tuple[str, str]:
    """A ``news`` table row's ``embeddings`` key: kind ``news``, ``<item>#title`` or
    ``<item>#p<n>`` (database's verdicts)."""
    return "news", str(row["id"])


def topic_key(row: Dict[str, Any]) -> Tuple[str, str]:
    """A ``news_aux`` row's ``embeddings`` key: kind ``kg_topic``, ``<item>#<topic id>``, as a
    podcast item's topic."""
    return "kg_topic", f"{row['episode_id']}#{row['source_id']}"


def _stored_or_embedded(
    engine: "Engine",
    keys: List[Tuple[str, str]],
    texts: List[str],
    model_id: str,
    *,
    allow_download: bool,
) -> Any:
    """One batch's vectors as float32: each text's stored vector where its ``text_hash`` matches
    (``db.embeddings``), the rest embedded with no transaction open, then stored."""
    import numpy as np

    from podcast_scraper.db.embeddings import lookup_vectors
    from podcast_scraper.search.two_tier_indexer import _embed_many

    kind = keys[0][0]
    pairs = [(object_id, text) for (_kind, object_id), text in zip(keys, texts)]
    with engine.connect() as conn:
        found = lookup_vectors(conn, kind, model_id, pairs)
    missing = found.missing
    if not missing:
        return np.asarray(found.found, dtype=np.float32)
    made = _embed_many(
        [texts[i] for i in missing],
        model_id,
        allow_download=allow_download,
        batch_size=ENCODE_BATCH,
    )
    with engine.begin() as conn:
        vectors = found.store(conn, [list(map(float, v)) for v in made])
    return np.asarray(vectors, dtype=np.float32)


def _embedded(
    rows: List[Dict[str, Any]],
    model_id: str,
    *,
    allow_download: bool,
    engine: Optional["Engine"] = None,
    key: Optional[Callable[[Dict[str, Any]], Tuple[str, str]]] = None,
) -> Any:
    """Every row's ``text`` embedded, in ``EMBED_BATCH``-row encode calls, as one float32 array of
    shape ``(len(rows), dim)`` in row order. The rows themselves are not changed. With ``engine``
    and ``key``, a row keeps its stored vector and only the rest are embedded (and stored)."""
    import numpy as np

    from podcast_scraper.search.two_tier_indexer import _embed_many

    texts = [str(row["text"]) for row in rows]
    out = None
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        if engine is not None and key is not None:
            part = _stored_or_embedded(
                engine,
                [key(row) for row in rows[start : start + EMBED_BATCH]],
                batch,
                model_id,
                allow_download=allow_download,
            )
        else:
            part = _embed_many(
                batch,
                model_id,
                allow_download=allow_download,
                batch_size=ENCODE_BATCH,
            )
        if out is None:
            out = np.empty((len(texts), part.shape[1]), dtype=np.float32)
        out[start : start + len(part)] = part
    return out


def _vector_column(vectors: Any) -> Any:
    """A float32 array of shape ``(n, dim)`` as the tables' ``embedding`` column type,
    ``fixed_size_list<float>[dim]``, without a copy per row."""
    import pyarrow as pa

    return pa.FixedSizeListArray.from_arrays(pa.array(vectors.reshape(-1)), vectors.shape[1])


def _batches(rows: List[Dict[str, Any]], vectors: Any, schema: Any) -> Any:
    """``rows`` with their ``vectors`` as a reader of ``WRITE_BATCH``-row batches of ``schema``,
    each built when Lance asks for it."""
    import pyarrow as pa

    def batches() -> Any:
        for start in range(0, len(rows), WRITE_BATCH):
            part = rows[start : start + WRITE_BATCH]
            yield pa.RecordBatch.from_arrays(
                [
                    (
                        _vector_column(vectors[start : start + len(part)])
                        if field.name == "embedding"
                        else pa.array([row[field.name] for row in part], type=field.type)
                    )
                    for field in schema
                ],
                schema=schema,
            )

    return pa.RecordBatchReader.from_batches(schema, batches())


def build_news_table(
    lance_dir: Path,
    rows: List[Dict[str, Any]],
    model_id: str,
    *,
    allow_download: bool,
    engine: Optional["Engine"] = None,
) -> int:
    """Rebuild the ``news`` table from ``rows`` (:func:`news_rows`); returns the row count. No
    rows drops it. With ``engine``, a row whose text is unchanged keeps its stored vector."""
    import lancedb  # type: ignore[import-untyped]
    import pyarrow as pa

    db = lancedb.connect(str(lance_dir))
    if not rows:
        if TABLE in db.table_names():
            db.drop_table(TABLE)
        return 0
    # Embed everything before touching the table: a failure here keeps the old table serving.
    vectors = _embedded(rows, model_id, allow_download=allow_download, engine=engine, key=news_key)
    # Every column of an _item_rows row is text, so no batch infers another type from a null.
    schema = pa.schema(
        [pa.field(name, pa.string()) for name in rows[0]]
        + [pa.field("embedding", pa.list_(pa.float32(), vectors.shape[1]))]
    )
    table = db.create_table(TABLE, data=_batches(rows, vectors, schema), mode="overwrite")
    try:
        table.create_fts_index("text", replace=True)
    except Exception as exc:  # noqa: BLE001 - keyword leg degrades to vector-only
        logger.warning("news FTS index not built: %s", exc)
    return len(rows)


def build_news_aux_table(
    lance_dir: Path,
    rows: List[Dict[str, Any]],
    model_id: str,
    *,
    allow_download: bool,
    engine: Optional["Engine"] = None,
) -> int:
    """Rebuild the ``news_aux`` table (``aux`` schema) from ``rows`` (:func:`news_topic_rows`);
    returns the row count. With ``engine``, a row whose text is unchanged keeps its stored
    vector."""
    import lancedb

    from podcast_scraper.search.backends.lancedb_backend import _aux_schema

    db = lancedb.connect(str(lance_dir))
    if not rows:
        if AUX_TABLE in db.table_names():
            db.drop_table(AUX_TABLE)
        return 0
    # Embed everything before touching the table: a failure here keeps the old table serving.
    vectors = _embedded(rows, model_id, allow_download=allow_download, engine=engine, key=topic_key)
    schema = _aux_schema(vectors.shape[1])
    db.create_table(AUX_TABLE, data=_batches(rows, vectors, schema), mode="overwrite")
    return len(rows)


def _ranked(rows: Sequence[Dict[str, Any]]) -> List[str]:
    return [str(r.get("item_id") or "") for r in rows]


def search_news(
    lance_dir: Path,
    query: str,
    model_id: str,
    *,
    top_k: int = 10,
    since: Optional[str] = None,
) -> List[Tuple[str, float]]:
    """``(item_id, score)`` for the best-matching news items, one per item, best first. Scores are
    reciprocal-rank fusion of the keyword and vector legs (``1/(60 + rank)`` summed), the same
    form the podcast search uses, so the two lists merge by score. No table: no news."""
    import lancedb

    from podcast_scraper.search.two_tier_indexer import _embed

    db = lancedb.connect(str(lance_dir))
    if TABLE not in db.table_names():
        return []
    table = db.open_table(TABLE)
    if since and not _DAY.fullmatch(since):
        raise ValueError(f"since must be a day, YYYY-MM-DD: {since!r}")
    where = f"published_at >= '{since}'" if since else None
    legs: List[List[str]] = []
    vector = _embed(query, model_id, allow_download=False)
    vq = table.search(vector, vector_column_name="embedding").limit(_POOL)
    if where:
        vq = vq.where(where, prefilter=True)
    legs.append(_ranked(vq.to_list()))
    try:
        kq = table.search(query, query_type="fts").limit(_POOL)
        if where:
            kq = kq.where(where, prefilter=True)
        legs.append(_ranked(kq.to_list()))
    except Exception as exc:  # noqa: BLE001 - no FTS index: vector only
        logger.warning("news keyword search failed, vector results only: %s", exc)
    scores: Dict[str, float] = {}
    for leg in legs:
        seen: set = set()
        rank = 0
        for item_id in leg:
            if item_id in seen:
                continue
            seen.add(item_id)
            rank += 1
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (_RRF_K + rank)
    ordered = sorted(scores, key=lambda i: (-scores[i], i))
    return [(i, scores[i]) for i in ordered[:top_k]]
