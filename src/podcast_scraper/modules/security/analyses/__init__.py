"""Threat reports as a content type: what a publisher wrote about an attack, a group or a malware,
beside podcasts and news. Studio lists them; their texts are read and searched and never shown."""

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

NAME = "threat_report"
#: The one kind of document an item holds: the report's text.
REPORT = "report"
#: What a library is called on screen, by its transport.
LIBRARIES = {orkl.NAME: "ORKL"}
#: What each library says of the use of its reports, by its name on screen.
TERMS = {"ORKL": orkl.TERMS}


def _number(link: str) -> Tuple[str, str]:
    """A report's public number in a catalogue of reports: its address (``report_knowledge``)."""
    from podcast_scraper.modules.security.libraries import address

    return "url", address(link)


def _identity(item: SourceItem) -> str:
    """One page is one report, whichever library lists it."""
    return url_identity(item.url) if item.url else item.item_id


def _shape(doc: Dict[str, Any], item: ItemContext) -> Dict[str, Any]:
    """The shared document, with the library's own name in place of its address."""
    feed = {**(doc.get("feed") or {}), "title": LIBRARIES.get(str(item.transport), "Reports")}
    return {"content_type": NAME, **doc, "feed": feed}


def _restore(doc: Dict[str, Any], body: str) -> SourceItem:
    """A stored report as its library listed it, so that ``rederive_only`` reads it again under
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


REPORTS = ContentType(
    name=NAME,
    id_scheme="item",
    stage_profile=StageProfile(name=NAME, stages=frozenset({SUMMARY, KG})),
    default_transport=orkl.NAME,
    card_kind="report",
    label="Threat reports",
    identity=_identity,
    source_kind="report",
    shape_metadata=_shape,
    restore_item=_restore,
    # As much as an article, until it is measured: a report is written, not said.
    group_weight=0.5,
    text_shape=WRITTEN,
    document_kinds=(REPORT,),
    keeps_versions=False,
    index_spec=IndexSpec(document_kinds=(REPORT,), searchable=True, part=written_index_part),
    catalogued=True,
    # The text is its publisher's: read here, and read there by a person (ADR-179).
    shows_text=False,
    terms_of=lambda library: TERMS.get(library or ""),
    catalogue_number=_number,
)

TYPES: Tuple[ContentType, ...] = (REPORTS,)
TRANSPORTS: Tuple[Transport, ...] = (orkl.TRANSPORT,)
