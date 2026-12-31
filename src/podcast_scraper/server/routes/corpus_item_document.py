"""GET /api/corpus/items/document: a catalogued item's text, insights and entities.

For the items of a catalogued content type other than podcasts and news. Who may read is the
transcript route's rule (``operator_viewer``, an item in review an admin's alone). The text is
given only for a type that declares ``ContentType.shows_text`` (ADR-179), a page at a time; so
are the quotes of its insights, which are the text's own words.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from podcast_scraper.content_types import catalogued_types, registry
from podcast_scraper.db import intents, knowledge
from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.news_items import NEWS_ARTICLE
from podcast_scraper.server.catalog_cache import studio_catalog
from podcast_scraper.server.corpus_catalog import CatalogEpisodeRow
from podcast_scraper.server.pathutil import resolve_corpus_path_param
from podcast_scraper.server.schemas import (
    DocumentCatalogueThing,
    DocumentEntity,
    DocumentInsight,
    DocumentQuote,
    DocumentSegment,
    DocumentSourceTerms,
    ItemDocumentResponse,
)
from podcast_scraper.server.viewer_access import operator_viewer

router = APIRouter(tags=["corpus"])

_PASSAGE = re.compile(r"^([a-z0-9_]+)\.p([0-9]{1,6})$")
_NOT_FOUND = "No such item to read."


def _find(
    conn: Any,
    root: Path,
    metadata_relpath: Optional[str],
    item_id: Optional[str],
    *,
    viewer: Viewer,
) -> Optional[CatalogEpisodeRow]:
    """The catalogued row of another type ``viewer`` may see, by its path or its item id."""
    types = set(catalogued_types()) - {NEWS_ARTICLE}
    if not types:
        return None
    by_id = intents.item_id_of(conn, item_id) if item_id else None
    for row in studio_catalog(root, viewer=viewer):
        if row.content_type not in types:
            continue
        if metadata_relpath:
            if row.metadata_relative_path == metadata_relpath:
                return row
        elif by_id is not None and row.item_id == by_id:
            return row
    return None


@router.get("/corpus/items/document", response_model=ItemDocumentResponse)
def corpus_item_document(
    request: Request,
    path: Optional[str] = Query(default=None, description="Corpus root."),
    metadata_relpath: Optional[str] = Query(default=None, description="The item's metadata path."),
    item_id: Optional[str] = Query(
        default=None, description="The item's id, in place of metadata_relpath (a search hit's)."
    ),
    kind: Optional[str] = Query(
        default=None, description="A document kind of the type; default its first."
    ),
    offset: Optional[int] = Query(default=None, ge=0, description="First segment of the page."),
    limit: int = Query(default=100, ge=1, le=500, description="Segments in the page."),
    passage: Optional[str] = Query(
        default=None, description="A search hit's passage: the page holding it, without offset."
    ),
    context: bool = Query(default=True, description="Also the insights and entities."),
    viewer: Viewer = Depends(operator_viewer),
) -> ItemDocumentResponse:
    """One page of a catalogued item's stored text, with its insights and the entities it names."""
    anchor = getattr(request.app.state, "output_dir", None)
    if path is not None and path.strip():
        root = resolve_corpus_path_param(path, anchor)
    elif anchor is not None:
        root = Path(anchor).expanduser().resolve()
    else:
        raise HTTPException(status_code=400, detail="path is required without a default corpus.")
    if not metadata_relpath and not item_id:
        raise HTTPException(status_code=400, detail="metadata_relpath or item_id is required.")
    with read_connection(corpus_ro_engine()) as conn:
        row = _find(conn, root, metadata_relpath, item_id, viewer=viewer)
        if row is None or row.item_id is None:
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        return _response(
            conn,
            root,
            row,
            row.item_id,
            kind=kind,
            offset=offset,
            limit=limit,
            passage=passage,
            context=context,
            viewer=viewer,
        )


def _response(
    conn: Any,
    root: Path,
    row: CatalogEpisodeRow,
    row_id: int,
    *,
    kind: Optional[str],
    offset: Optional[int],
    limit: int,
    passage: Optional[str],
    context: bool,
    viewer: Viewer,
) -> ItemDocumentResponse:
    ctype = registry()[0][row.content_type]
    natural_id = str(intents.natural_id_of(conn, row_id))
    wanted = _PASSAGE.match(passage or "")
    if wanted and wanted.group(1) in ctype.document_kinds:
        kind = wanted.group(1)
    else:
        wanted = None
    if kind is not None and kind not in ctype.document_kinds:
        raise HTTPException(status_code=400, detail="That type holds no such document kind.")
    held = [k for k in ctype.document_kinds if intents.reading_document(conn, row_id, k)]
    kind = kind or (held[0] if held else None)
    document_id = intents.reading_document(conn, row_id, kind) if kind else None
    link = intents.item_link(conn, row_id)
    terms = ctype.terms_of(row.feed_title) if ctype.terms_of else None
    thing = None
    if ctype.catalogue_number is not None and link:
        thing = knowledge.numbered(conn, *ctype.catalogue_number(link))
    out = ItemDocumentResponse(
        path=str(root),
        metadata_relative_path=row.metadata_relative_path,
        item_id=natural_id,
        content_type=row.content_type,
        title=row.episode_title,
        publish_date=row.publish_date,
        link=link,
        source_terms=(
            DocumentSourceTerms(name=terms.name, licence=terms.licence, url=terms.url or None)
            if terms
            else None
        ),
        catalogued_as=DocumentCatalogueThing(**thing) if thing else None,
        text_shown=ctype.shows_text and document_id is not None,
        text_reason=(
            "type_does_not_show_text"
            if not ctype.shows_text
            else None if document_id is not None else "no_document"
        ),
    )
    if ctype.shows_text and document_id is not None:
        if wanted:
            out.target_seq = intents.paragraph_seq(conn, row_id, document_id, int(wanted.group(2)))
        start = offset
        if start is None:
            start = 0 if out.target_seq is None else max(0, out.target_seq - min(10, limit // 4))
        total, page = intents.document_page(conn, row_id, document_id, offset=start, limit=limit)
        out.kind, out.kinds, out.total_segments, out.offset = kind, held, total, start
        out.segments = [DocumentSegment(**s) for s in page]
    if not context:
        return out
    out.entities = _entities(conn, row_id)
    if ctype.serves_gi:
        out.insights = _insights(
            conn, row_id, document_id, viewer=viewer, with_quotes=ctype.shows_text
        )
    return out


def _entities(conn: Any, row_id: int) -> list[DocumentEntity]:
    out: dict[str, DocumentEntity] = {}
    for e in intents.item_entities_of(conn, [row_id]):
        key = str(e["canonical_id"])
        if e["placeholder"] or e["filler"] or key in out:
            continue
        out[key] = DocumentEntity(id=key, type=str(e["type"]), label=str(e["label"]))
    return list(out.values())


def _insights(
    conn: Any, row_id: int, document_id: Optional[int], *, viewer: Viewer, with_quotes: bool
) -> list[DocumentInsight]:
    documents = intents.evidence_documents(conn, row_id)
    return [
        DocumentInsight(
            id=str(i["natural_id"]),
            text=str(i["text"]),
            insight_type=str(i["insight_type"]),
            quotes=[
                DocumentQuote(
                    text=q["text"],
                    start_seq=q["start_seq"],
                    start_offset=q["start_offset"],
                    end_seq=q["end_seq"],
                    end_offset=q["end_offset"],
                    speaker=q.get("speaker"),
                    section=q.get("section"),
                    page=q.get("page"),
                    in_text=documents.get(q["natural_id"]) == document_id,
                )
                for q in (i["quotes"] if with_quotes else ())
            ],
        )
        for i in intents.item_insights(conn, [row_id], viewer=viewer)
    ]
