"""The Podcasting 2.0 namespace of a channel or an item, kept whole (RFC-136 §1-§2).

:func:`podcast_ns_block` returns ``{"elements": [...], "fields": {...}}``:

- ``elements``: every child in the ``podcast:`` namespace, in feed order, as
  ``{"tag", "attrs", "text", "children"}``, so a later feature reads what the feed said without
  fetching it again. Tags this module does not know are kept the same way.
- ``fields``: the typed values a feature reads, derived from ``elements`` plus the classic
  ``itunes:season`` / ``itunes:episodeType`` / ``itunes:new-feed-url``. A value that does not
  parse stays out of ``fields``; its element is still in ``elements``.

Returns ``None`` when the element carries none of it, so metadata written for a feed without the
namespace is unchanged.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET  # nosec B405
from typing import Any, Dict, List, Optional

PODCAST_NS = "https://podcastindex.org/namespace/1.0"
_ITUNES_NS = "http://www.itunes.com/dtds/podcast-1.0.dtd"

#: Element text is cut here; the namespace's longest text element (``txt``) allows 4,000.
TEXT_MAX = 4000
#: An item's or channel's elements stop here (a feed with thousands of ``person`` lines).
ELEMENTS_MAX = 200

_ATTR_MAX = 2000


def _local(tag: Any) -> Optional[str]:
    if not isinstance(tag, str) or not tag.startswith("{" + PODCAST_NS + "}"):
        return None
    return tag.split("}", 1)[1]


def _text(elem: ET.Element) -> Optional[str]:
    text = (elem.text or "").strip()
    return text[:TEXT_MAX] if text else None


def _record(elem: ET.Element, tag: str) -> Dict[str, Any]:
    attrs = {str(k): str(v)[:_ATTR_MAX] for k, v in elem.attrib.items()}
    children = []
    for child in elem:
        name = _local(child.tag)
        if name is not None:
            children.append(_record(child, name))
    return {"tag": tag, "attrs": attrs, "text": _text(elem), "children": children}


def _int(value: Optional[str]) -> Optional[int]:
    try:
        return int(str(value).strip()) if value is not None else None
    except ValueError:
        return None


def _float(value: Optional[str]) -> Optional[float]:
    try:
        return float(str(value).strip()) if value is not None else None
    except ValueError:
        return None


def _bool(value: Optional[str]) -> Optional[bool]:
    v = (value or "").strip().lower()
    return True if v in ("yes", "true") else False if v in ("no", "false") else None


def _drop_none(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None and v != [] and v != {}}


def _alternate(rec: Dict[str, Any]) -> Dict[str, Any]:
    a = rec["attrs"]
    sources = [
        _drop_none({"uri": c["attrs"].get("uri"), "content_type": c["attrs"].get("contentType")})
        for c in rec["children"]
        if c["tag"] == "source" and c["attrs"].get("uri")
    ]
    integrity = next(
        (
            _drop_none({"type": c["attrs"].get("type"), "value": c["attrs"].get("value")})
            for c in rec["children"]
            if c["tag"] == "integrity"
        ),
        None,
    )
    return _drop_none(
        {
            "type": a.get("type"),
            "length": _int(a.get("length")),
            "bitrate": _float(a.get("bitrate")),
            "height": _int(a.get("height")),
            "lang": a.get("lang"),
            "title": a.get("title"),
            "rel": a.get("rel"),
            "codecs": a.get("codecs"),
            "default": _bool(a.get("default")),
            "sources": sources,
            "integrity": integrity,
        }
    )


def _person(rec: Dict[str, Any], level: str) -> Optional[Dict[str, Any]]:
    a = rec["attrs"]
    if not rec["text"]:
        return None
    return _drop_none(
        {
            "name": rec["text"],
            "role": a.get("role"),
            "group": a.get("group"),
            "img": a.get("img"),
            "href": a.get("href"),
            "level": level,
        }
    )


def _image(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    a = rec["attrs"]
    if rec["tag"] == "images":
        srcset = a.get("srcset")
        return {"srcset": srcset, "deprecated": True} if srcset else None
    if not a.get("href"):
        return None
    return _drop_none(
        {
            "href": a.get("href"),
            "alt": a.get("alt"),
            "aspect_ratio": a.get("aspect-ratio"),
            "width": _int(a.get("width")),
            "height": _int(a.get("height")),
            "type": a.get("type"),
            "purpose": a.get("purpose"),
        }
    )


def _itunes_text(elem: ET.Element, name: str) -> Optional[str]:
    found = elem.find("{" + _ITUNES_NS + "}" + name)
    if found is None:
        return None
    return _text(found)


def _fields(elem: ET.Element, elements: List[Dict[str, Any]], level: str) -> Dict[str, Any]:
    by: Dict[str, List[Dict[str, Any]]] = {}
    for rec in elements:
        by.setdefault(rec["tag"], []).append(rec)

    def first(tag: str) -> Optional[Dict[str, Any]]:
        return by.get(tag, [None])[0]

    f: Dict[str, Any] = {}
    people = [p for p in (_person(r, level) for r in by.get("person", [])) if p]
    images = [i for i in (_image(r) for r in by.get("image", []) + by.get("images", [])) if i]
    funding = [
        _drop_none({"url": r["attrs"].get("url"), "text": r["text"]})
        for r in by.get("funding", [])
        if r["attrs"].get("url")
    ]
    locations = [
        _drop_none(
            {
                "name": r["text"],
                "rel": r["attrs"].get("rel"),
                "geo": r["attrs"].get("geo"),
                "osm": r["attrs"].get("osm"),
                "country": r["attrs"].get("country"),
            }
        )
        for r in by.get("location", [])
    ]
    txt = [
        _drop_none({"purpose": r["attrs"].get("purpose"), "text": r["text"]})
        for r in by.get("txt", [])
    ]
    f.update(
        {
            "people": people,
            "images": images,
            "funding": funding,
            "location": [loc for loc in locations if loc],
            "txt": [t for t in txt if t],
        }
    )
    lic = first("license")
    if lic is not None:
        f["license"] = _drop_none({"value": lic["text"], "url": lic["attrs"].get("url")})

    if level == "show":
        guid = first("guid")
        locked = first("locked")
        medium = first("medium")
        freq = first("updateFrequency")
        podping = first("podping")
        f.update(
            {
                "podcast_guid": guid["text"] if guid else None,
                "locked": (
                    _drop_none(
                        {"value": _bool(locked["text"]), "owner": locked["attrs"].get("owner")}
                    )
                    if locked
                    else None
                ),
                "medium": medium["text"] if medium else None,
                "update_frequency": (
                    _drop_none(
                        {
                            "text": freq["text"],
                            "rrule": freq["attrs"].get("rrule"),
                            "complete": _bool(freq["attrs"].get("complete")),
                            "dtstart": freq["attrs"].get("dtstart"),
                        }
                    )
                    if freq
                    else None
                ),
                "uses_podping": _bool(podping["attrs"].get("usesPodping")) if podping else None,
                "trailers": [
                    _drop_none(
                        {
                            "url": r["attrs"].get("url"),
                            "title": r["text"],
                            "pubdate": r["attrs"].get("pubdate"),
                            "length": _int(r["attrs"].get("length")),
                            "type": r["attrs"].get("type"),
                            "season": _int(r["attrs"].get("season")),
                        }
                    )
                    for r in by.get("trailer", [])
                    if r["attrs"].get("url")
                ],
                "new_feed_url": _itunes_text(elem, "new-feed-url"),
            }
        )
    else:
        season = first("season")
        episode = first("episode")
        chapters = first("chapters")
        itunes_season = _int(_itunes_text(elem, "season"))
        f.update(
            {
                "alternates": [_alternate(r) for r in by.get("alternateEnclosure", [])],
                "chapters": (
                    _drop_none(
                        {"url": chapters["attrs"].get("url"), "type": chapters["attrs"].get("type")}
                    )
                    if chapters and chapters["attrs"].get("url")
                    else None
                ),
                "soundbites": [
                    _drop_none(
                        {
                            "start": _float(r["attrs"].get("startTime")),
                            "duration": _float(r["attrs"].get("duration")),
                            "title": r["text"],
                        }
                    )
                    for r in by.get("soundbite", [])
                    if _float(r["attrs"].get("startTime")) is not None
                ],
                "transcripts": [
                    _drop_none(
                        {
                            "url": r["attrs"].get("url"),
                            "type": r["attrs"].get("type"),
                            "language": r["attrs"].get("language"),
                            "rel": r["attrs"].get("rel"),
                        }
                    )
                    for r in by.get("transcript", [])
                    if r["attrs"].get("url")
                ],
                "content_links": [
                    _drop_none({"href": r["attrs"].get("href"), "text": r["text"]})
                    for r in by.get("contentLink", [])
                    if r["attrs"].get("href")
                ],
                "season": (
                    _drop_none(
                        {
                            "number": _int(season["text"]) if season else itunes_season,
                            "name": season["attrs"].get("name") if season else None,
                        }
                    )
                    or None
                ),
                "episode": (
                    (
                        _drop_none(
                            {
                                "number": _float(episode["text"]),
                                "display": episode["attrs"].get("display"),
                            }
                        )
                        or None
                    )
                    if episode
                    else None
                ),
                "episode_type": _itunes_text(elem, "episodeType"),
            }
        )
    return _drop_none(f)


def podcast_ns_block(elem: Optional[ET.Element], *, level: str) -> Optional[Dict[str, Any]]:
    """The ``podcast_ns`` block of a ``<channel>`` (``level="show"``) or an ``<item>``
    (``level="episode"``), or ``None`` when it carries no namespace element and no classic tag
    this module reads."""
    if elem is None:
        return None
    elements: List[Dict[str, Any]] = []
    for child in elem:
        name = _local(child.tag)
        if name is None:
            continue
        if len(elements) >= ELEMENTS_MAX:
            break
        elements.append(_record(child, name))
    fields = _fields(elem, elements, level)
    if not elements and not fields:
        return None
    return {"elements": elements, "fields": fields}


def tag_names(block: Optional[Dict[str, Any]]) -> List[str]:
    """The distinct tag names in a block's ``elements``, sorted."""
    if not isinstance(block, dict):
        return []
    elements = block.get("elements")
    if not isinstance(elements, list):
        return []
    return sorted(
        {e["tag"] for e in elements if isinstance(e, dict) and isinstance(e.get("tag"), str)}
    )
