"""RSS feed parsing and episode metadata extraction."""

from __future__ import annotations

import logging
import re

# Bandit: parsing handled via defusedxml safe APIs
import xml.etree.ElementTree as ET  # nosec B405
from datetime import date, datetime, timezone
from html import unescape
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
from urllib.parse import urljoin

from defusedxml.ElementTree import fromstring as safe_fromstring, ParseError as DefusedXMLParseError

from .. import config, models

if TYPE_CHECKING:
    from ..models import Episode, RssFeed
else:
    Episode = models.Episode  # type: ignore[assignment]
    RssFeed = models.RssFeed  # type: ignore[assignment]
from ..utils import filesystem

logger = logging.getLogger(__name__)

# Time conversion constants
SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600

# Duration parsing constants
DURATION_PARTS_HHMMSS = 3
DURATION_PARTS_MMSS = 2
DURATION_PARTS_SS = 1

_ITUNES_TITLE_TAG = "{http://www.itunes.com/dtds/podcast-1.0.dtd}title"
_ATOM_TITLE_TAG = "{http://www.w3.org/2005/Atom}title"


def parse_rss_items(xml_bytes: bytes) -> Tuple[str, List[str], List[ET.Element]]:
    """Parse RSS XML and extract channel title, authors, and items.

    Args:
        xml_bytes: Raw RSS feed XML content

    Returns:
        Tuple of (channel_title, list_of_authors, list_of_items)
    """
    if not xml_bytes:
        logger.warning("parse_rss_items: empty xml_bytes — feed fetch likely failed silently")
        return "", [], []
    # ADR-100 parallel: surface a suspicious HTML body returned as
    # ``application/rss+xml`` (some CDN error pages do this). Trips the
    # log at WARNING level; doesn't fail-up because the parse below will
    # either succeed or surface its own error.
    head = xml_bytes[:200].lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        logger.warning(
            "parse_rss_items: response body looks like HTML, not RSS XML — "
            "likely a CDN/origin error page disguised as 200 OK (first 80 bytes: %r)",
            xml_bytes[:80],
        )
    try:
        root = safe_fromstring(xml_bytes)
        if root is None:
            return "", [], []
        channel = root.find("channel")
        if channel is None:
            channel = next(
                (e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("channel")),
                None,
            )
        title = ""
        authors: List[str] = []
        if channel is not None:
            t = channel.find("title")
            if t is None:
                t = next(
                    (
                        e
                        for e in channel.iter()
                        if isinstance(e.tag, str) and e.tag.endswith("title")
                    ),
                    None,
                )
            if t is not None and t.text:
                title = t.text.strip()

            # Extract author tags from channel (top-level only)
            # RSS 2.0: <author> (should be only one at channel level)
            # iTunes: <itunes:author> and <itunes:owner> (can help confirm host)
            # Note: We only look at direct children of channel, not nested elements

            # RSS 2.0 author (channel-level only, should be single)
            author_elem = channel.find("author")
            if author_elem is not None and author_elem.text:
                author_text = author_elem.text.strip()
                if author_text:
                    authors.append(author_text)

            # iTunes author (channel-level only)
            itunes_author_elem = channel.find("{http://www.itunes.com/dtds/podcast-1.0.dtd}author")
            if itunes_author_elem is not None and itunes_author_elem.text:
                itunes_author_text = itunes_author_elem.text.strip()
                if itunes_author_text and itunes_author_text not in authors:
                    authors.append(itunes_author_text)

            # iTunes owner (channel-level only, can help confirm host)
            # Format: <itunes:owner><itunes:name>Name</itunes:name></itunes:owner>
            itunes_owner_elem = channel.find("{http://www.itunes.com/dtds/podcast-1.0.dtd}owner")
            if itunes_owner_elem is not None:
                itunes_owner_name_elem = itunes_owner_elem.find(
                    "{http://www.itunes.com/dtds/podcast-1.0.dtd}name"
                )
                if itunes_owner_name_elem is not None and itunes_owner_name_elem.text:
                    itunes_owner_text = itunes_owner_name_elem.text.strip()
                    if itunes_owner_text and itunes_owner_text not in authors:
                        authors.append(itunes_owner_text)

            items = list(channel.findall("item"))
            if not items:
                items = [e for e in channel if isinstance(e.tag, str) and e.tag.endswith("item")]
        else:
            items = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("item")]
        return title, authors, items
    except DefusedXMLParseError as exc:
        # Real parse error — promote from DEBUG to WARNING so the operator
        # can distinguish "feed legitimately has zero items" from
        # "feed body was malformed and we silently dropped it on the floor".
        logger.warning(
            "parse_rss_items: defusedxml ParseError (%s); feed body length=%d",
            exc,
            len(xml_bytes),
        )
        return "", [], []
    except Exception:
        logger.warning("parse_rss_items: unexpected error parsing RSS XML", exc_info=True)
        return "", [], []


def find_transcript_urls(item: ET.Element, base_url: str) -> List[Tuple[str, Optional[str]]]:
    """Find all transcript URLs in an RSS item.

    Args:
        item: RSS item element
        base_url: Base URL for resolving relative URLs

    Returns:
        List of (url, type) tuples
    """
    candidates: List[Tuple[str, Optional[str]]] = []
    for el in item.iter():
        tag = el.tag
        if isinstance(tag, str) and tag.lower().endswith("transcript"):
            url_attr = el.attrib.get("url") or el.attrib.get("href")
            if url_attr:
                t = el.attrib.get("type")
                resolved_url = urljoin(base_url, url_attr.strip())
                candidates.append((resolved_url, (t.strip() if t else None)))

    for el in item.findall("transcript"):
        if el.text and el.text.strip():
            resolved_url = urljoin(base_url, el.text.strip())
            candidates.append((resolved_url, None))

    seen = set()
    unique: List[Tuple[str, Optional[str]]] = []
    for u, t in candidates:
        key = (u, t or "")
        if key in seen:
            continue
        seen.add(key)
        unique.append((u, t))
    return unique


def find_enclosure_media(item: ET.Element, base_url: str) -> Optional[Tuple[str, Optional[str]]]:
    """Find the enclosure media URL in an RSS item.

    Args:
        item: RSS item element
        base_url: Base URL for resolving relative URLs

    Returns:
        Tuple of (url, type) or None if not found
    """
    for el in item.iter():
        if isinstance(el.tag, str) and el.tag.lower().endswith("enclosure"):
            url_attr = el.attrib.get("url")
            if url_attr:
                resolved_url = urljoin(base_url, url_attr.strip())
                return resolved_url, (el.attrib.get("type") or None)
    return None


#: Formats the pipeline can actually normalise to plain text + timed segments. Anything else is
#: stored raw, so choosing it poisons every downstream consumer (#1975).
_NORMALISABLE_TRANSCRIPT_HINTS: Tuple[str, ...] = ("vtt", "srt", "subrip")


def _first_normalisable(
    candidates: List[Tuple[str, Optional[str]]],
) -> Optional[Tuple[str, Optional[str]]]:
    """First candidate the transcript parser can turn into text + segments, else None."""
    for url, mime in candidates:
        haystack = f"{(mime or '').lower()} {url.lower()}"
        if any(hint in haystack for hint in _NORMALISABLE_TRANSCRIPT_HINTS):
            return url, mime
    return None


def choose_transcript_url(
    candidates: List[Tuple[str, Optional[str]]], prefer_types: List[str]
) -> Optional[Tuple[str, Optional[str]]]:
    """Choose the best transcript URL from candidates based on preferred types.

    With no explicit ``prefer_types`` this used to return ``candidates[0]`` — document order,
    which is the publisher's choice and not ours. Buzzsprout lists ``text/html`` first, so In
    Moscow's Shadows episode 261 stored its 372,532-char transcript *viewer page* as the
    transcript: ~7.9x bloat that is markup, not speech. Every LLM read of that episode then blew
    both the 32,768-token context window and the 150,000-char quote budget, and its §5i score
    (``both=0``) measured the model's ability to read HTML soup rather than the show (#1975).

    Only vtt/srt are parsed to text + segments downstream; everything else is written raw. So when
    the caller expresses no preference, pick a format we can actually normalise before falling
    back to document order.

    Args:
        candidates: List of (url, type) tuples
        prefer_types: List of preferred MIME types or file extensions

    Returns:
        Chosen (url, type) tuple or None
    """
    if not candidates:
        return None
    if not prefer_types:
        return _first_normalisable(candidates) or candidates[0]

    lowered = [(u, t.lower() if t else None) for (u, t) in candidates]
    for pref in prefer_types:
        p = pref.lower().strip()
        for idx, (u, t_lower) in enumerate(lowered):
            orig_url, orig_type = candidates[idx]
            if (t_lower and p in t_lower) or orig_url.lower().endswith(p):
                return orig_url, orig_type
    # No preference matched — same reasoning as the empty-prefer_types path above.
    return _first_normalisable(candidates) or candidates[0]


#: Tags whose start or end ends a paragraph, and the line break tag (``keep_paragraphs`` only).
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "ul",
        "ol",
        "li",
        "blockquote",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "pre",
        "table",
        "tr",
    }
)
_LINE_BREAK = "\n"
_PARAGRAPH_BREAK = "\n\n"


class _HTMLStripper(HTMLParser):
    """Simple HTML tag stripper that preserves spacing between text segments."""

    def __init__(self):
        super().__init__()
        self.text_parts = []
        self.last_was_tag = False
        #: Text pieces and break markers in document order (read by ``get_paragraphs``).
        self.pieces: list = []

    def handle_data(self, data):
        """Handle text data between tags."""
        if data.strip():  # Only add non-empty text
            self.text_parts.append(data.strip())
            self.last_was_tag = False
        if data:
            self.pieces.append(data)

    def handle_starttag(self, tag, _attrs):
        """Handle opening tags - add space if previous was tag.

        _attrs is required by html.parser.HTMLParser interface but unused here.
        """
        if self.last_was_tag and self.text_parts:
            # Ensure space between tags that might have had text between them
            pass
        self.last_was_tag = True
        # A list item or table row starts a line; any other block starts a paragraph.
        if tag in ("br", "li", "tr"):
            self.pieces.append(_LINE_BREAK)
        elif tag in _BLOCK_TAGS:
            self.pieces.append(_PARAGRAPH_BREAK)

    def handle_startendtag(self, tag, attrs):
        """``<br/>``: a line break like ``<br>``."""
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        """Handle closing tags - mark that we just saw a tag."""
        self.last_was_tag = True
        if tag in _BLOCK_TAGS and tag not in ("li", "tr"):
            self.pieces.append(_PARAGRAPH_BREAK)

    def get_text(self):
        """Join text parts with single spaces."""
        return " ".join(self.text_parts)

    def get_paragraphs(self) -> str:
        """The text with its paragraphs and line breaks (#2477): break tags become newlines,
        newlines in the text are kept, spaces within a line collapse, and at most one blank line
        separates paragraphs."""
        return _normalise_paragraphs("".join(self.pieces))


def _normalise_paragraphs(text: str) -> str:
    lines = [re.sub(r"[ \t\f\v\r]+", " ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _strip_html(text: str, *, keep_paragraphs: bool = False) -> str:
    """Strip HTML tags from text and decode HTML entities, preserving spacing.

    This function sanitizes HTML content by:
    1. Decoding HTML entities (&amp; -> &, &lt; -> <, etc.)
    2. Stripping HTML tags while preserving spacing between text segments
    3. Normalizing whitespace (multiple spaces -> single space)

    With ``keep_paragraphs`` (episode descriptions, #2477) the publisher's paragraphs and line
    breaks survive as newlines instead (see ``_HTMLStripper.get_paragraphs``).

    Args:
        text: Text potentially containing HTML
        keep_paragraphs: keep paragraph and line breaks as ``\\n\\n`` and ``\\n``

    Returns:
        Plain text with HTML tags removed, entities decoded, and proper spacing preserved
    """
    if not text:
        return ""

    # First decode HTML entities (e.g., &amp; -> &, &lt; -> <)
    text = unescape(text)

    # Strip HTML tags using parser that preserves spacing
    stripper = _HTMLStripper()
    try:
        stripper.feed(text)
        if keep_paragraphs:
            stripper.close()
            return stripper.get_paragraphs()
        cleaned = stripper.get_text()
    except Exception:
        # Fallback: simple regex-based stripping if parser fails
        # Remove HTML tags but preserve spacing
        cleaned = re.sub(r"<[^>]+>", " ", text)  # Replace tags with space
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Normalize whitespace: multiple spaces/newlines/tabs -> single space
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


def _plain_title_from_element(elem: Optional[ET.Element]) -> str:
    """Return stripped, HTML-free text from a title-like element."""
    if elem is None:
        return ""
    parts = [t for t in elem.itertext() if t.strip()]
    raw = "".join(parts).strip() if parts else (elem.text or "").strip()
    if not raw:
        return ""
    return _strip_html(raw).strip()


def _channel_language(xml_bytes: bytes) -> Optional[str]:
    """The channel-level ``<language>`` from feed XML, RAW — ``"en-US"``, ``"es-ES"``, ``"pt_BR"``.

    Nothing read this tag before (#2172): ``feed.language`` on disk was the RUN CONFIG written
    back out, so every episode in the corpus claimed the profile's language regardless of what
    its publisher declared.

    Returns the text as the feed gave it. Normalization is the caller's job via
    :func:`podcast_scraper.languages.normalize_language_tag`, so the raw value stays available
    for the operator who has to judge an odd tag.

    Parsed here rather than widening :func:`parse_rss_items`, whose 3-tuple return is unpacked
    at 18 call sites — the same reason :func:`_channel_description` exists.
    """
    if not xml_bytes:
        return None
    try:
        root = safe_fromstring(xml_bytes)
    except (DefusedXMLParseError, ValueError, TypeError):
        return None
    if root is None:
        return None
    channel = root.find("channel")
    if channel is None:
        channel = next(
            (e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("channel")),
            None,
        )
    if channel is None:
        return None
    lang_elem = channel.find("language")
    if lang_elem is None:
        lang_elem = next(
            (e for e in channel.iter() if isinstance(e.tag, str) and e.tag.endswith("language")),
            None,
        )
    if lang_elem is not None and lang_elem.text:
        # str() is explicit because ElementTree's `.text` is loosely typed; the sibling
        # _channel_description gets the same guarantee by routing through _strip_html.
        text = str(lang_elem.text).strip()
        if text:
            return text
    return None


def _channel_podcast_ns(xml_bytes: bytes) -> Optional[dict]:
    """The channel's Podcasting 2.0 block (RFC-136, :func:`podcast_ns.podcast_ns_block`)."""
    from .podcast_ns import podcast_ns_block

    if not xml_bytes:
        return None
    try:
        root = safe_fromstring(xml_bytes)
    except (DefusedXMLParseError, ValueError, TypeError):
        return None
    if root is None:
        return None
    channel = root.find("channel")
    if channel is None:
        channel = next(
            (e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("channel")),
            None,
        )
    return podcast_ns_block(channel, level="show")


def _channel_description(xml_bytes: bytes) -> Optional[str]:
    """The channel-level ``<description>`` from feed XML — the show's blurb, which usually
    names the host(s) ("hosted by …").

    Parsed here rather than widening :func:`parse_rss_items` (whose 3-tuple return is unpacked
    by ~17 call sites) so host detection can finally read the show description (#1169). Returns
    ``None`` when the XML is unparsable or carries no channel description.
    """
    if not xml_bytes:
        return None
    try:
        root = safe_fromstring(xml_bytes)
    except (DefusedXMLParseError, ValueError, TypeError):
        return None
    if root is None:
        return None
    channel = root.find("channel")
    if channel is None:
        channel = next(
            (e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("channel")),
            None,
        )
    if channel is None:
        return None
    desc_elem = channel.find("description")
    if desc_elem is None:
        desc_elem = next(
            (e for e in channel.iter() if isinstance(e.tag, str) and e.tag.endswith("description")),
            None,
        )
    if desc_elem is not None and desc_elem.text:
        return _strip_html(desc_elem.text.strip())
    return None


def extract_episode_title(item: ET.Element, idx: int) -> Tuple[str, str]:
    """Extract episode title from RSS item and create safe filename version.

    Prefer Apple Podcasts ``itunes:title`` when present (often the human episode title),
    then RSS 2.0 ``title``, then Atom ``title``, then any element whose tag ends with
    ``title``. Falls back to ``episode_{idx}`` when none are usable.

    Args:
        item: RSS item element
        idx: Episode index number

    Returns:
        Tuple of (original_title, safe_filename_title)
    """
    candidates: List[str] = []

    itunes_el = item.find(_ITUNES_TITLE_TAG)
    t_itunes = _plain_title_from_element(itunes_el)
    if t_itunes:
        candidates.append(t_itunes)

    title_el = item.find("title")
    if title_el is None:
        title_el = next(
            (e for e in item.iter() if isinstance(e.tag, str) and e.tag == "title"),
            None,
        )
    t_rss = _plain_title_from_element(title_el)
    if t_rss:
        candidates.append(t_rss)

    atom_el = item.find(_ATOM_TITLE_TAG)
    t_atom = _plain_title_from_element(atom_el)
    if t_atom:
        candidates.append(t_atom)

    ep_title = ""
    if candidates:
        ep_title = candidates[0]
    else:
        wildcard = next(
            (e for e in item.iter() if isinstance(e.tag, str) and e.tag.endswith("title")),
            None,
        )
        ep_title = _plain_title_from_element(wildcard)

    if not ep_title:
        ep_title = f"episode_{idx}"
    ep_title_safe = filesystem.sanitize_filename(ep_title)
    return ep_title, ep_title_safe


def extract_feed_metadata(
    xml_bytes: bytes, base_url: str
) -> tuple[Optional[str], Optional[str], Optional[datetime]]:
    """Extract additional feed-level metadata from RSS XML.

    Args:
        xml_bytes: Raw RSS feed XML content
        base_url: Base URL for resolving relative URLs

    Returns:
        Tuple of (description, image_url, last_updated) where each may be None
    """
    try:
        root = safe_fromstring(xml_bytes)
        if root is None:
            return None, None, None
        channel = root.find("channel")
        if channel is None:
            channel = next(
                (e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("channel")),
                None,
            )

        if channel is None:
            return None, None, None

        description = None
        desc_elem = channel.find("description")
        if desc_elem is None:
            desc_elem = next(
                (
                    e
                    for e in channel.iter()
                    if isinstance(e.tag, str) and e.tag.endswith("description")
                ),
                None,
            )
        if desc_elem is not None and desc_elem.text:
            description = _strip_html(desc_elem.text.strip())

        image_url = None
        # RSS 2.0 image
        image_elem = channel.find("image")
        if image_elem is not None:
            url_elem = image_elem.find("url")
            if url_elem is not None and url_elem.text:
                image_url = urljoin(base_url, url_elem.text.strip())
        # iTunes image
        if not image_url:
            itunes_image_elem = channel.find("{http://www.itunes.com/dtds/podcast-1.0.dtd}image")
            if itunes_image_elem is not None:
                href = itunes_image_elem.attrib.get("href")
                if href:
                    image_url = urljoin(base_url, href.strip())

        last_updated = None
        # RSS 2.0 lastBuildDate
        last_build_elem = channel.find("lastBuildDate")
        if last_build_elem is not None and last_build_elem.text:
            try:
                from email.utils import parsedate_to_datetime

                date_tuple = parsedate_to_datetime(last_build_elem.text.strip())
                if date_tuple:
                    last_updated = date_tuple
            # Intentional fallback for date parsing
            except Exception:  # nosec B110
                pass
        # Atom updated
        if not last_updated:
            atom_updated_elem = channel.find("{http://www.w3.org/2005/Atom}updated")
            if atom_updated_elem is not None and atom_updated_elem.text:
                try:
                    from datetime import datetime

                    last_updated = datetime.fromisoformat(
                        atom_updated_elem.text.strip().replace("Z", "+00:00")
                    )
                # Intentional fallback for date parsing
                except Exception:  # nosec B110
                    pass

        return description, image_url, last_updated
    except Exception:
        # If any part of extraction fails, return None values
        # This ensures the function always returns a tuple of 3 values
        return None, None, None


def extract_feed_category(xml_bytes: bytes) -> Optional[str]:
    """Extract the podcast's primary category from RSS XML (BS.1).

    Prefers ``<itunes:category text="...">`` (the standard podcast taxonomy), falling back to a
    plain RSS 2.0 ``<category>``. Returns the FIRST (primary) category's top-level text — nested
    iTunes subcategories are ignored for a single browsable facet. None when the feed carries none.
    """
    try:
        root = safe_fromstring(xml_bytes)
        if root is None:
            return None
        channel = root.find("channel")
        if channel is None:
            channel = next(
                (e for e in root.iter() if isinstance(e.tag, str) and e.tag.endswith("channel")),
                None,
            )
        if channel is None:
            return None
        # iTunes category (attribute-carried) first — the podcast-standard taxonomy.
        itunes_cat = channel.find("{http://www.itunes.com/dtds/podcast-1.0.dtd}category")
        if itunes_cat is not None:
            text = itunes_cat.attrib.get("text")
            if text and str(text).strip():
                return str(text).strip()
        # Plain RSS 2.0 <category> (namespace-agnostic).
        rss_cat = next(
            (e for e in channel.iter() if isinstance(e.tag, str) and e.tag.endswith("category")),
            None,
        )
        if rss_cat is not None:
            text = rss_cat.attrib.get("text") or rss_cat.text
            if text and str(text).strip():
                return str(text).strip()
        return None
    except Exception:
        return None


def _extract_duration_seconds(item: ET.Element) -> Optional[int]:
    """Extract episode duration in seconds from iTunes duration element.

    Args:
        item: RSS item element

    Returns:
        Duration in seconds, or None if not found or invalid
    """
    itunes_duration_elem = item.find("{http://www.itunes.com/dtds/podcast-1.0.dtd}duration")
    if itunes_duration_elem is None or not itunes_duration_elem.text:
        return None

    duration_str = itunes_duration_elem.text.strip()
    try:
        parts = duration_str.split(":")
        if len(parts) == DURATION_PARTS_HHMMSS:  # HH:MM:SS
            hours, minutes, seconds = map(int, parts)
            return hours * SECONDS_PER_HOUR + minutes * SECONDS_PER_MINUTE + seconds
        elif len(parts) == DURATION_PARTS_MMSS:  # MM:SS
            minutes, seconds = map(int, parts)
            return minutes * SECONDS_PER_MINUTE + seconds
        elif len(parts) == DURATION_PARTS_SS:  # SS
            return int(parts[0])
    except (ValueError, IndexError):
        # Invalid duration format (e.g., non-numeric, malformed string)
        # Return None as documented in function signature
        pass
    return None


def _extract_episode_number(item: ET.Element) -> Optional[int]:
    """Extract episode number from iTunes episode element.

    Args:
        item: RSS item element

    Returns:
        Episode number, or None if not found or invalid
    """
    itunes_episode_elem = item.find("{http://www.itunes.com/dtds/podcast-1.0.dtd}episode")
    if itunes_episode_elem is None or not itunes_episode_elem.text:
        return None

    try:
        return int(itunes_episode_elem.text.strip())
    except ValueError:
        return None


def _extract_image_url(item: ET.Element, base_url: str) -> Optional[str]:
    """Extract episode image URL from iTunes image element.

    Args:
        item: RSS item element
        base_url: Base URL for resolving relative URLs

    Returns:
        Image URL, or None if not found
    """
    itunes_image_elem = item.find("{http://www.itunes.com/dtds/podcast-1.0.dtd}image")
    if itunes_image_elem is None:
        return None

    href = itunes_image_elem.attrib.get("href")
    if href:
        return urljoin(base_url, href.strip())
    return None


def extract_item_guid(item: ET.Element) -> Optional[str]:
    """Extract the ``<guid>`` of an RSS item, or None.

    Single source of truth for GUID extraction so feed-side selection (#876
    existing-only filter) matches the GUID format that was persisted to episode
    metadata at ingest time, byte-for-byte after strip.
    """
    guid_elem = item.find("guid")
    if guid_elem is None:
        return None
    guid = guid_elem.text.strip() if guid_elem.text else None
    # Some feeds use guid as attribute
    if not guid:
        guid = guid_elem.attrib.get("isPermaLink")
        if guid == "false" and guid_elem.text:
            guid = guid_elem.text.strip()
    return guid


def extract_episode_metadata(
    item: ET.Element, base_url: str
) -> tuple[
    Optional[str], Optional[str], Optional[str], Optional[int], Optional[int], Optional[str]
]:
    """Extract additional episode-level metadata from RSS item.

    Args:
        item: RSS item element
        base_url: Base URL for resolving relative URLs

    Returns:
        Tuple of (description, guid, link, duration_seconds, episode_number, image_url)
        where each may be None
    """
    description = None
    desc_elem = item.find("description")
    if desc_elem is None:
        desc_elem = item.find("summary")
    if desc_elem is None:
        desc_elem = next(
            (e for e in item.iter() if isinstance(e.tag, str) and e.tag.endswith("description")),
            None,
        )
    if desc_elem is None:
        desc_elem = next(
            (e for e in item.iter() if isinstance(e.tag, str) and e.tag.endswith("summary")), None
        )
    if desc_elem is not None and desc_elem.text:
        description = _strip_html(desc_elem.text.strip())

    guid = extract_item_guid(item)

    link = None
    link_elem = item.find("link")
    if link_elem is not None:
        if link_elem.text:
            link = urljoin(base_url, link_elem.text.strip())
        else:
            href = link_elem.attrib.get("href")
            if href:
                link = urljoin(base_url, href.strip())

    duration_seconds = _extract_duration_seconds(item)
    episode_number = _extract_episode_number(item)
    image_url = _extract_image_url(item, base_url)

    return description, guid, link, duration_seconds, episode_number, image_url


def extract_episode_authors(item: ET.Element) -> List[str]:
    """Extract episode-level author/creator information from RSS item (Issue #380).

    Checks multiple RSS fields for episode-level author information:
    - RSS 2.0 `<author>` tag
    - iTunes `<itunes:author>` tag
    - Dublin Core `<dc:creator>` tag

    Args:
        item: RSS item element

    Returns:
        List of author names (deduplicated, cleaned)
    """
    authors: List[str] = []
    author_elem = item.find("author")
    if author_elem is not None and author_elem.text:
        authors.append(author_elem.text.strip())
    itunes_author_elem = item.find("{http://www.itunes.com/dtds/podcast-1.0.dtd}author")
    if itunes_author_elem is not None and itunes_author_elem.text:
        authors.append(itunes_author_elem.text.strip())
    dc_creator_elem = item.find("{http://purl.org/dc/elements/1.1/}creator")
    if dc_creator_elem is not None and dc_creator_elem.text:
        authors.append(dc_creator_elem.text.strip())
    cleaned_authors = []
    for author in authors:
        author_clean = author.strip()
        if "<" in author_clean and ">" in author_clean:
            author_clean = author_clean.split("<")[0].strip()
        if author_clean and author_clean not in cleaned_authors:
            cleaned_authors.append(author_clean)
    return cleaned_authors


#: Podcasting 2.0 namespace (``<podcast:person role="host">``).
_PODCAST_NS = "https://podcastindex.org/namespace/1.0"
#: A byline names several people: "Carla Zane, Lucia Lemos & Kayla Robson", "EconTalk: Russ
#: Roberts".
_BYLINE_SPLIT = re.compile(r"\s*(?:,|;|&|:|\band\b)\s*")


def extract_episode_people_stated(item: ET.Element) -> List[Dict[str, Optional[str]]]:
    """Who the RSS item itself says is on this episode, as stated, one entry per name.

    ``source`` is ``author`` / ``itunes_author`` / ``dc_creator`` (a byline: a credit list, hosts
    and guests and producers alike, no role) or ``podcast_person`` (with its ``role`` attribute,
    lower-cased, ``host`` when absent as the namespace defines). ``raw`` is the field's text. No
    filtering happens here: whether a name is a person, and what it may do in naming, is decided
    where it is used. An item that states nothing gives ``[]``.
    """
    out: List[Dict[str, Optional[str]]] = []
    seen = set()

    def add(name: str, source: str, role: Optional[str], raw: str) -> None:
        name = " ".join(name.split())
        key = (name.casefold(), source, role)
        if name and key not in seen:
            seen.add(key)
            out.append({"name": name, "source": source, "role": role, "raw": raw})

    for tag, source in (
        ("author", "author"),
        ("{http://www.itunes.com/dtds/podcast-1.0.dtd}author", "itunes_author"),
        ("{http://purl.org/dc/elements/1.1/}creator", "dc_creator"),
    ):
        elem = item.find(tag)
        raw = (elem.text or "").strip() if elem is not None else ""
        if not raw:
            continue
        text = raw.split("<")[0] if "<" in raw and ">" in raw else raw
        text = re.sub(r"\S+@\S+\s*\(([^)]*)\)", r"\1", text)  # RSS <author>: "x@y.z (Name)"
        for part in _BYLINE_SPLIT.split(text):
            add(part.strip(), source, None, raw)
    for person in item.findall(f"{{{_PODCAST_NS}}}person"):
        raw = (person.text or "").strip()
        if raw:
            add(raw, "podcast_person", (person.get("role") or "host").strip().lower(), raw)
    return out


def extract_episode_published_date(item: ET.Element) -> Optional[datetime]:
    """Extract published date from RSS item.

    Args:
        item: RSS item element

    Returns:
        Parsed datetime object or None if not available
    """
    from datetime import datetime

    # RSS 2.0 pubDate
    pub_date_elem = item.find("pubDate")
    if pub_date_elem is not None and pub_date_elem.text:
        try:
            from email.utils import parsedate_to_datetime

            date_tuple = parsedate_to_datetime(pub_date_elem.text.strip())
            if date_tuple:
                return date_tuple
        # Intentional fallback for date parsing
        except Exception:  # nosec B110
            pass

    # Atom published
    atom_published_elem = item.find("{http://www.w3.org/2005/Atom}published")
    if atom_published_elem is not None and atom_published_elem.text:
        try:
            return datetime.fromisoformat(atom_published_elem.text.strip().replace("Z", "+00:00"))
        # Intentional fallback for date parsing
        except Exception:  # nosec B110
            pass

    # Atom updated (fallback)
    atom_updated_elem = item.find("{http://www.w3.org/2005/Atom}updated")
    if atom_updated_elem is not None and atom_updated_elem.text:
        try:
            return datetime.fromisoformat(atom_updated_elem.text.strip().replace("Z", "+00:00"))
        # Intentional fallback for date parsing
        except Exception:  # nosec B110
            pass

    return None


def published_date_for_episode_filter(item: ET.Element) -> Optional[date]:
    """Normalize item publication time to a calendar date for range filtering.

    Timezone-aware datetimes are converted to UTC before taking the date.
    Used by :func:`prepare_episodes_from_feed` with ``episode_since`` /
    ``episode_until`` (GitHub #521).

    Args:
        item: RSS or Atom ``item`` element.

    Returns:
        Calendar date in UTC for aware timestamps, or naive local date; ``None``
        if no parseable publication time.
    """
    dt = extract_episode_published_date(item)
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).date()
    return dt.date()


def extract_episode_description(item: ET.Element) -> Optional[str]:
    """Extract episode description from RSS item and strip HTML.

    Args:
        item: RSS item element

    Returns:
        Description text with HTML stripped, or None if not found
    """
    desc_el = item.find("description")
    if desc_el is None:
        desc_el = next(
            (e for e in item.iter() if isinstance(e.tag, str) and e.tag.endswith("description")),
            None,
        )
    if desc_el is not None:
        # Get text content - RSS descriptions often contain HTML
        desc_text = desc_el.text or ""
        # Also check for CDATA or nested text content
        if not desc_text and desc_el.itertext():
            desc_text = "".join(desc_el.itertext())

        if desc_text:
            # Strip HTML tags, keeping the publisher's paragraphs and line breaks (#2477).
            cleaned = _strip_html(desc_text.strip(), keep_paragraphs=True)
            return cleaned if cleaned else None
    return None


def create_episode_from_item(
    item: ET.Element, idx: int, feed_base_url: str
) -> Episode:  # type: ignore[valid-type]
    """Create an Episode object from an RSS item.

    Args:
        item: RSS item element
        idx: Episode index number
        feed_base_url: Base URL for resolving relative URLs

    Returns:
        Episode object with all metadata populated
    """
    title, title_safe = extract_episode_title(item, idx)
    transcript_urls = find_transcript_urls(item, feed_base_url)
    media = find_enclosure_media(item, feed_base_url)
    media_url, media_type = media if media else (None, None)

    return Episode(  # type: ignore[no-any-return]
        idx=idx,
        title=title,
        title_safe=title_safe,
        item=item,
        transcript_urls=transcript_urls,
        media_url=media_url,
        media_type=media_type,
        # The LLM host/guest role prompt reads title + description; wire the per-item
        # blurb so it is no longer silently None everywhere (review: dead episode_description).
        description=extract_episode_description(item),
    )


def fetch_and_parse_rss(cfg: config.Config) -> RssFeed:  # type: ignore[valid-type]
    """Fetch RSS feed from URL and parse it into an RssFeed object.

    Args:
        cfg: Configuration object with RSS URL and request settings

    Returns:
        An RssFeed dataclass containing feed title, items, and base URL

    Raises:
        ValueError: If fetch or parse fails
    """
    if cfg.rss_url is None:
        raise ValueError("RSS URL is required")

    from . import downloader as rss_downloader, feed_cache

    cached_rss = feed_cache.read_cached_rss(cfg.rss_url)
    if cached_rss is not None:
        rss_bytes = cached_rss
        feed_base_url = cfg.rss_url
    else:
        resp = rss_downloader.fetch_rss_feed_url(
            cfg.rss_url, cfg.user_agent, cfg.timeout, stream=False
        )
        if resp is None:
            raise ValueError("Failed to fetch RSS feed.")
        try:
            rss_bytes = resp.content
            # httpx.Response.url is an httpx.URL object; downstream ``urljoin``
            # expects a plain str.
            feed_base_url = str(resp.url) if resp.url else cfg.rss_url
        finally:
            resp.close()

    try:
        feed_title, feed_authors, items = parse_rss_items(rss_bytes)
    except (DefusedXMLParseError, ValueError) as exc:
        raise ValueError(f"Failed to parse RSS XML: {exc}") from exc

    if cached_rss is None:
        feed_cache.write_cached_rss(cfg.rss_url, rss_bytes)

    from .licence import channel_licence_from_bytes

    return RssFeed(  # type: ignore[no-any-return]
        title=feed_title,
        authors=feed_authors,
        items=items,
        base_url=feed_base_url,
        description=_channel_description(rss_bytes),
        language=_channel_language(rss_bytes),
        licence=channel_licence_from_bytes(rss_bytes, feed_base_url, cfg.rss_url),
        podcast_ns=_channel_podcast_ns(rss_bytes),
    )
