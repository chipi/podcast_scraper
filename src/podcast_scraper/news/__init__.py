"""News, public's second built-in content type (ADR-177 decision 5; E05, News 1.0).

An article is identified by its normalised canonical URL, so one article over two transports is
one item. Its transport lists URLs; the type fetches each page and extracts its main text
(``fetch``), and writes its metadata in the News 1.0 contract's shape (``document``). It runs
summary and KG, never GI (E05 decisions), and never audio, transcription or ad cleaning.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

from ..content_types import (
    ARTICLE,
    ContentType,
    IndexSpec,
    ItemContext,
    KG,
    SourceItem,
    StageProfile,
    SUMMARY,
    TRANSLATION,
    Transport,
    url_identity,
    WRITTEN,
)
from ..languages import primary_language
from ..news_items import is_shown as _news_is_shown, NEWS_ARTICLE
from . import document, extract, fetch, graph, guardian, hn, rss

#: Why a stage is skipped, as the processing manifest records it.
SKIP_TRANSLATION_OFF = "translation_off"
SKIP_NOT_WHOLE_TEXT = "not_whole_text"


def _stage_skip_reason(item: ItemContext, stage: str) -> Optional[str]:
    """News 1.0 does not translate unless the source's ``translate`` switch is on (operator,
    2026-11-18): an article not in English (or in a language nobody could tell) is written as it
    is, and no stage runs English prompts over it. A teaser or video body is never enriched as if
    whole (contract ``text_status``): it gets its KG, not a summary of its one to three
    sentences."""
    english = primary_language(item.fields.get("language")) == "en"
    if not english and item.fields.get("translate") is not True:
        return SKIP_TRANSLATION_OFF if stage in (TRANSLATION, SUMMARY, KG) else None
    if stage == SUMMARY and item.fields.get("text_status") in (
        extract.TEXT_TEASER,
        extract.TEXT_VIDEO,
    ):
        return SKIP_NOT_WHOLE_TEXT
    return None


def _identity(item: SourceItem) -> str:
    if not item.url:
        raise ValueError(f"a news item has no URL (transport id {item.item_id!r})")
    return url_identity(item.url)


def _entity_items(root: Any, viewer: Any) -> Sequence[Tuple[str, Dict[str, Any]]]:
    """The articles' appearances (``server.news_access.entity_items``), imported when read: the
    server package imports this one."""
    from ..server.news_access import entity_items

    return entity_items(root, viewer=viewer)


def _entity_items_naming(
    conn: Any, natural_ids: Any, nodes_of: Any, viewer: Any
) -> Sequence[Tuple[str, Dict[str, Any]]]:
    """:func:`_entity_items` keyed (``server.news_access.entity_items_naming``), imported when
    read, as that one is."""
    from ..server.news_access import entity_items_naming

    return entity_items_naming(conn, natural_ids, nodes_of, viewer=viewer)


def _index_part(run: Any) -> None:
    from ..search.news_index import index_news_items

    index_news_items(run)


NEWS = ContentType(
    name=NEWS_ARTICLE,
    id_scheme="item",
    stage_profile=StageProfile(name=NEWS_ARTICLE, stages=frozenset({TRANSLATION, SUMMARY, KG})),
    default_transport=rss.NAME,
    card_kind="article",
    label="News",
    identity=_identity,
    source_kind="news",
    fetch_body=fetch.fetch_body,
    shape_metadata=document.shape,
    kg_extend=graph.extend,
    restore_item=document.restore_item,
    stage_skip_reason=_stage_skip_reason,
    also_listed=document.also_listed,
    join_scope=graph.publisher_scope,
    is_shown=_news_is_shown,
    entity_items=_entity_items,
    entity_items_naming=_entity_items_naming,
    # The operator, 2026-12-11 (RFC-139 O2): articles count below episodes; a starting weight
    # until the measured table of how many themes and storylines change at each candidate.
    group_weight=0.5,
    text_shape=WRITTEN,
    document_kinds=(ARTICLE,),
    keeps_versions=True,
    serves_gi=True,
    index_spec=IndexSpec(document_kinds=(ARTICLE,), searchable=True, part=_index_part),
)

TYPES: Tuple[ContentType, ...] = (NEWS,)
TRANSPORTS: Tuple[Transport, ...] = (rss.TRANSPORT, hn.TRANSPORT, guardian.TRANSPORT)
