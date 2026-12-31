"""One item's search documents read from corpus rows, the file build's ``(doc_id, text, meta)``.

:func:`episode_docs_from_rows` returns, for the kinds the public repo owns, the rows
``search.indexer._collect_docs_for_episode`` returns for the same episode, in the same order, with
the same ``(doc_id, text)``: the per-episode fingerprint hashes those pairs, so a difference
re-embeds the episode. Every text and id is made by the function the file build calls
(``indexer._kg_vector_row``, ``_episode_text_rows``, ``_transcript_chunk_rows``); only where their
inputs come from differs.

What is read, and from where:

- ``kg_topic`` / ``kg_entity``: ``item_nodes`` (each node's own properties in this item through
  ``artifacts_from_rows.kg_node_properties``, in the file's node order) joined to ``entities``
  for the written id and type;
- ``episode_title``: ``content_items.title``, none when it is the catalog's ``(untitled)`` fallback;
- ``episode_description``, ``summary_short`` and the summary bullets: ``content_items.type_attrs``;
- transcript chunks: the segments of the item's served analysis document joined in ``seq`` order,
  chunked as the file build chunks its body. The document is the one the file build's file maps
  to: ``<base>.adfree.txt`` (variant ``adfree``) when the item has it, else ``<base>.txt`` (``en``
  for a translated episode, else ``raw``, in the episode's own language);
- the source-language layer of a translated episode: the ``raw`` document.

:func:`episode_docs_from_rows` returns only those. :func:`item_docs_from_rows` adds what the
extension's ``stage_hooks.index_rows_from_rows`` makes (insight and quote rows), ahead of them as
the file build puts ``index_rows`` ahead, and ``indexer._attach_grounding_confidence`` on the
insight rows, from ``insights.grounding_confidence`` (``insights.natural_id`` is the GI node id).
Not here: storylines and news. :func:`item_chunk_rows` cuts the transcript chunks to their
``search_chunks`` rows. ``search.two_tier_rows`` builds the index from these.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.engine import Connection

from podcast_scraper import stage_hooks
from podcast_scraper.db.artifacts_from_rows import kg_node_properties, with_node_role
from podcast_scraper.db.graph import not_superseded
from podcast_scraper.db.importers.corpus_documents import (
    ANALYSIS,
    joined_body,
    TRANSCRIPT,
    variant_for,
)
from podcast_scraper.db.schema import (
    content_items,
    documents,
    entities,
    insights,
    item_nodes,
    person_roles,
    segments,
    sources,
)
from podcast_scraper.languages import primary_language, TARGET_LANGUAGE
from podcast_scraper.search.corpus_scope import normalize_feed_id, vector_doc_scope_tag
from podcast_scraper.search.indexer import (
    _episode_text_rows,
    _kg_vector_row,
    _rows_with_text_metadata,
    _transcript_chunk_rows,
)

Row = Tuple[str, str, Dict[str, Any]]

#: ``content_items.title`` of an episode whose metadata names none (``server.corpus_catalog``'s
#: ``_episode_title``); the file build emits no title row for it.
UNTITLED = "(untitled)"

#: The KG 2.x node type of an ``entities.type``, the names ``indexer._kg_vector_row`` reads.
_NODE_TYPE = {"person": "Person", "org": "Organization", "topic": "Topic", "object": "Object"}


def summary_row_text(attrs: Dict[str, Any]) -> Any:
    """The ``summary_short`` row's text: the prose ``summary_text`` when the row's
    ``summary_is_prose`` is set, else the stored ``summary_short``. New runs write none (batch 4
    item A19), so an item without prose from a new run has no such row."""
    if attrs.get("summary_is_prose") is True and attrs.get("summary_text"):
        return attrs.get("summary_text")
    return attrs.get("summary_short")


#: The old private name, for any caller that imports it.
_summary_row_text = summary_row_text


def _kg_rows(
    conn: Connection, item_id: int, scope_tag: str, episode_id: str, feed_id: Any, published: Any
) -> List[Row]:
    """One row per canonical entity the item's KG names (plan row 22, M1): the id is the
    canonical's, as every reader names an entity, and the text the item's own node's; two members
    of one group in an item are one row, the first in the file's node order."""
    canon = entities.alias("canon")
    found = conn.execute(
        select(canon.c.natural_id, canon.c.type, item_nodes.c.props, person_roles.c.role)
        .select_from(
            with_node_role(
                item_nodes.join(entities, entities.c.entity_id == item_nodes.c.entity_id).join(
                    canon, canon.c.entity_id == entities.c.canonical_id
                )
            )
        )
        .where(item_nodes.c.item_id == item_id)
        .order_by(item_nodes.c.position)
    ).all()
    rows: List[Row] = []
    seen: set[str] = set()
    for natural_id, kind, props, role in found:
        if natural_id in seen:
            continue
        seen.add(natural_id)
        row = _kg_vector_row(
            _NODE_TYPE.get(kind),
            natural_id,
            kg_node_properties(kind, natural_id, props if isinstance(props, dict) else {}, role),
            scope_tag,
            episode_id,
            feed_id,
            published,
        )
        if row is not None:
            rows.append(row)
    return rows


def _served_variants(conn: Connection, item_id: int) -> Dict[str, int]:
    """``variant -> document_id`` of the item's served transcript document of each variant: the
    one nothing supersedes (``graph.not_superseded``), not the highest version."""
    found = conn.execute(
        select(documents.c.variant, documents.c.document_id).where(
            documents.c.item_id == item_id,
            documents.c.kind == TRANSCRIPT,
            not_superseded(documents),
        )
    ).all()
    return {variant: document_id for variant, document_id in found}


def _chunked_documents(
    conn: Connection, item_id: int, episode_language: Optional[str]
) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """``(analysis document, source-layer document, the analysis chunks' language)`` the build
    chunks. An ``en`` document is the swap having happened (``translation_swap_happened``): the
    English render is the analysis body and the ``raw`` document (``<base>.<lang>.txt``) the
    source layer. A never-translated episode has its one body ``raw``
    (``corpus_documents.file_variant``) in its own language, and no source layer, as the file
    build indexes it."""
    variants = _served_variants(conn, item_id)
    translated = "en" in variants and episode_language not in (None, TARGET_LANGUAGE)
    source_document = variants.get("raw") if translated else None
    chunk_language = TARGET_LANGUAGE if translated else episode_language
    chosen = variant_for(ANALYSIS, variants, episode_language)
    analysis = variants.get(chosen) if chosen is not None else None
    return analysis, source_document, chunk_language


def item_chunk_rows(conn: Connection, item_id: int, rows: List[Row]) -> Optional[List[dict]]:
    """The ``search_chunks`` rows of the transcript chunks in ``rows`` (:func:`item_docs_from_rows`'
    for the item), each cut against the served document it was chunked from, the analysis body or
    the source layer (plan row 22, H1: the rows build writes them, so no file walk is needed and
    every chunk id the index holds has its row). ``None`` when a chunked body holds a ``\\r``: its
    offsets are in the newline-translated text the chunker read, not the stored segments'."""
    from podcast_scraper.db.search_chunks_writer import ChunkSpan, document_chunk_rows
    from podcast_scraper.search.indexer import INDEX_LAYER_KEY, INDEX_LAYER_SOURCE

    language = conn.execute(
        select(content_items.c.language).where(content_items.c.item_id == item_id)
    ).scalar_one_or_none()
    analysis, source_document, _ = _chunked_documents(
        conn, item_id, primary_language(language) or None
    )
    out: List[dict] = []
    for document_id, source_layer in ((analysis, False), (source_document, True)):
        spans = [
            ChunkSpan(doc_id, int(meta["char_start"]), int(meta["char_end"]))
            for doc_id, _t, meta in rows
            if meta.get("doc_type") == "transcript"
            and (meta.get(INDEX_LAYER_KEY) == INDEX_LAYER_SOURCE) == source_layer
            and meta.get("char_start") is not None
            and meta.get("char_end") is not None
        ]
        if document_id is None or not spans:
            continue
        if "\r" in joined_body(conn, item_id, document_id):
            return None
        out.extend(document_chunk_rows(conn, item_id, document_id, spans))
    return out


def _universal_newlines(text: str) -> str:
    """``Path.read_text``'s newline translation, which the file build reads its bodies through and
    ``corpus_documents.read_body`` (exact bytes) does not."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _body_and_times(
    conn: Connection, item_id: int, document_id: int
) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
    """The document's text as the file build reads it, and its char span -> time list in the
    chunker's shape (``indexer.body_timestamps``): one entry per segment with both times."""
    body = _universal_newlines(joined_body(conn, item_id, document_id))
    cuts = conn.execute(
        select(segments.c.text, segments.c.start_ms, segments.c.end_ms)
        .where(segments.c.item_id == item_id, segments.c.document_id == document_id)
        .order_by(segments.c.seq)
    ).all()
    times: List[Dict[str, Any]] = []
    cursor = 0
    after_cr = False
    for text, start_ms, end_ms in cuts:
        # A ``\r`` ending one segment and a ``\n`` starting the next are one newline in the joined
        # body, and the ``\r`` already counted it; translating each cut alone would count two.
        raw = text[1:] if after_cr and text.startswith("\n") else text
        after_cr = text.endswith("\r")
        cut = _universal_newlines(raw)
        # A cut carries the separator before its segment (a newline, a speaker label); the file
        # build times the segment's own text, so the span drops the whitespace around it.
        start = cursor + len(cut) - len(cut.lstrip())
        end = cursor + len(cut.rstrip())
        if start_ms is not None and end_ms is not None and end > start:
            times.append(
                {"char_start": start, "char_end": end, "start_ms": start_ms, "end_ms": end_ms}
            )
        cursor += len(cut)
    return body, times or None


def _attach_grounding_confidence(conn: Connection, item_id: int, rows: List[Row]) -> None:
    """``indexer._attach_grounding_confidence`` from rows: each insight row without one takes
    ``insights.grounding_confidence`` of the insight whose ``natural_id`` is the row's
    ``source_id`` (the GI node id); a NULL leaves no key. Payload only: the fingerprint does not
    hash it."""
    pending = [
        meta
        for _, _, meta in rows
        if meta.get("doc_type") == "insight"
        and meta.get("grounding_confidence") is None
        and isinstance(meta.get("source_id"), str)
    ]
    if not pending:
        return
    found = conn.execute(
        select(insights.c.natural_id, insights.c.grounding_confidence).where(
            insights.c.item_id == item_id,
            insights.c.natural_id.in_({meta["source_id"] for meta in pending}),
            insights.c.grounding_confidence.is_not(None),
        )
    ).all()
    by_id = {natural_id: float(conf) for natural_id, conf in found}
    for meta in pending:
        conf = by_id.get(meta["source_id"])
        if conf is not None:
            meta["grounding_confidence"] = conf


def episode_docs_from_rows(
    conn: Connection, item_id: int, *, target_tokens: int, overlap_tokens: int
) -> List[Row]:
    """The search documents of the item ``item_id`` that the public repo owns, read from rows
    (this module's docstring), as ``(doc_id, text, meta)`` with ``meta["text"]`` set as the file
    build leaves it. Empty for an unknown item."""
    return _docs(
        conn, item_id, target_tokens=target_tokens, overlap_tokens=overlap_tokens, hooks=False
    )


def item_docs_from_rows(
    conn: Connection, item_id: int, *, target_tokens: int, overlap_tokens: int
) -> List[Row]:
    """Every search document the build would index for the item, read from rows: the extension's
    ``stage_hooks.index_rows_from_rows`` rows first (where the file build puts ``index_rows``),
    then :func:`episode_docs_from_rows`' own, with the insight rows' ``grounding_confidence``
    attached from ``insights``. Empty for an unknown item."""
    return _docs(
        conn, item_id, target_tokens=target_tokens, overlap_tokens=overlap_tokens, hooks=True
    )


def _docs(
    conn: Connection, item_id: int, *, target_tokens: int, overlap_tokens: int, hooks: bool
) -> List[Row]:
    item = conn.execute(
        select(
            content_items.c.natural_id,
            content_items.c.title,
            content_items.c.published_at,
            content_items.c.language,
            content_items.c.type_attrs,
            sources.c.raw_feed_id,
            sources.c.title.label("source_title"),
        )
        .select_from(content_items.join(sources, sources.c.source_id == content_items.c.source_id))
        .where(content_items.c.item_id == item_id)
    ).first()
    if item is None:
        return []
    episode_id = item.natural_id
    feed_id = item.raw_feed_id
    published = item.published_at.isoformat() if item.published_at is not None else None
    attrs = item.type_attrs or {}
    scope_tag = vector_doc_scope_tag(normalize_feed_id(feed_id), episode_id)
    episode_language = primary_language(item.language) or None

    rows: List[Row] = []
    if hooks:
        rows.extend(
            stage_hooks.index_rows_from_rows(
                conn,
                item_id,
                scope_tag=scope_tag,
                episode_id=episode_id,
                raw_feed_id=feed_id,
                published=published,
            )
        )
    rows.extend(_kg_rows(conn, item_id, scope_tag, episode_id, feed_id, published))
    has_title = item.title != UNTITLED
    rows.extend(
        _episode_text_rows(
            scope_tag,
            episode_id,
            feed_id,
            published,
            title=item.title if has_title else None,
            description=attrs.get("description"),
            short_summary=summary_row_text(attrs),
            bullets=attrs.get("summary_bullets"),
            title_original=attrs.get("title_original"),
            description_original=attrs.get("description_original"),
        )
    )

    analysis, source_document, chunk_language = _chunked_documents(conn, item_id, episode_language)
    if analysis is not None:
        text, times = _body_and_times(conn, item_id, analysis)
        if text.strip():
            rows.extend(
                _transcript_chunk_rows(
                    text,
                    scope_tag,
                    episode_id,
                    feed_id,
                    published,
                    language=chunk_language,
                    target_tokens=target_tokens,
                    overlap_tokens=overlap_tokens,
                    timestamps=times,
                )
            )
    if source_document is not None:
        text, times = _body_and_times(conn, item_id, source_document)
        if text.strip():
            rows.extend(
                _transcript_chunk_rows(
                    text,
                    scope_tag,
                    episode_id,
                    feed_id,
                    published,
                    language=episode_language,
                    target_tokens=target_tokens,
                    overlap_tokens=overlap_tokens,
                    timestamps=times,
                    source_layer=True,
                )
            )

    if hooks:
        _attach_grounding_confidence(conn, item_id, rows)
    for _, _, meta in rows:
        meta["source_metadata_relative_path"] = attrs.get("metadata_relative_path") or ""
        if has_title:
            meta["episode_title"] = item.title
        if item.source_title:
            meta["feed_title"] = item.source_title
    return _rows_with_text_metadata(rows)
