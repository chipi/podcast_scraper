"""Threat analyses as a content type: what a publisher worked out and wrote about an attack, a
group or a malware. Finished intelligence, concise and made for a reader, not a summing up after
the fact. The security module brings the type; Studio lists its items beside podcasts and news,
and their texts are read and searched and never shown.

The libraries and STIX call such a publication a "report". That word is theirs, and the mapping
translates it."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from podcast_scraper.content_types import (
    ContentType,
    IndexSpec,
    ItemContext,
    KG,
    SourceItem,
    SourceTerms,
    StageProfile,
    SUMMARY,
    Transport,
    url_identity,
    WRITTEN,
    written_index_part,
)

from . import orkl

NAME = "threat_analysis"
#: The one kind of document an item holds: the text of the analysis.
ANALYSIS = "analysis"
#: What a library is called on screen, by its transport.
LIBRARIES = {orkl.NAME: "ORKL"}
#: What each library says of the use of its analyses, by its name on screen.
TERMS = {"ORKL": orkl.TERMS}


def _number(link: str) -> Tuple[str, str]:
    """An analysis's public number in a library of analyses: its address (``libraries``)."""
    from podcast_scraper.modules.security.libraries import address

    return "url", address(link)


def _identity(item: SourceItem) -> str:
    """One page is one analysis, whichever library lists it."""
    return url_identity(item.url) if item.url else item.item_id


def _shape(doc: Dict[str, Any], item: ItemContext) -> Dict[str, Any]:
    """The shared document, with the library's own name in place of its address."""
    feed = {**(doc.get("feed") or {}), "title": LIBRARIES.get(str(item.transport), "Analyses")}
    return {"content_type": NAME, **doc, "feed": feed}


def _restore(doc: Dict[str, Any], body: str) -> SourceItem:
    """A stored analysis as its library listed it, so that ``rederive_only`` reads it again under
    the same id, with its title, day and address. Without this it comes back as its id alone."""
    episode = doc.get("episode") or {}
    written = str(episode.get("guid") or doc.get("item_id") or "")
    fields = {
        "title": episode.get("title"),
        "published_at": episode.get("published_date"),
        "language": episode.get("language"),
    }
    return SourceItem(
        item_id=written.removeprefix(f"item:{NAME}:"),
        metadata={k: v for k, v in fields.items() if v},
        text=body,
        url=episode.get("link") or None,
    )


ANALYSES = ContentType(
    name=NAME,
    id_scheme="item",
    stage_profile=StageProfile(name=NAME, stages=frozenset({SUMMARY, KG})),
    default_transport=orkl.NAME,
    card_kind="analysis",
    label="Threat analyses",
    identity=_identity,
    source_kind="analysis",
    shape_metadata=_shape,
    restore_item=_restore,
    # As much as an article, until it is measured: an analysis is written, not said.
    group_weight=0.5,
    text_shape=WRITTEN,
    document_kinds=(ANALYSIS,),
    keeps_versions=False,
    index_spec=IndexSpec(document_kinds=(ANALYSIS,), searchable=True, part=written_index_part),
    catalogued=True,
    # The text is its publisher's: read here, and read there by a person (ADR-179).
    shows_text=False,
    terms_of=lambda library: TERMS.get(library or ""),
    catalogue_number=_number,
)

TYPES: Tuple[ContentType, ...] = (ANALYSES,)
TRANSPORTS: Tuple[Transport, ...] = (orkl.TRANSPORT,)
