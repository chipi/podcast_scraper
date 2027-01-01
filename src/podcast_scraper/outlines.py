"""Whether a point lies inside a country, by the country outlines the platform holds.

The outlines are data: the reference list ``country-outlines``, which the platform reads from the
database and this package ships as ``data/country_outlines.json`` (Natural Earth at 1:50 million,
public domain). They are coarse: a coast or a border is right to a few kilometres, and the
smallest countries have none. They follow who holds the land, which is not always what the ISO
codes say: where the two differ, a point is told to whoever watches either country. So an answer
here is worked out, never stated by a source, and whoever shows it says so. No request leaves the
installation for it.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from podcast_scraper import knowledge_reference

Ring = list[list[float]]
Polygon = list[Ring]


Boxed = dict[str, list[tuple[tuple[float, float, float, float], Polygon]]]
#: What the list says, worked out once for each content of it: its sha, every outline with the
#: box around each polygon, the areas that are part of a country, the land told to two, and the
#: list as bytes.
_built: Optional[tuple[str, Boxed, dict[str, str], list[Any], bytes]] = None


def _held() -> tuple[str, Boxed, dict[str, str], list[Any], bytes]:
    """The reference list ``country-outlines`` as it is now (``knowledge_reference``).

    ``part_of``: areas that the outlines' source draws apart and that have no ISO code of their
    own; a point there is in the country whose code covers it (they stay apart where the map is
    drawn). ``also_of``: land that the source draws with one country and that the ISO codes give
    to another, by a box around it (west, south, east, north); a point on that land is told to
    whoever watches either, since missing it for one of them would be the worse error."""
    global _built
    now = knowledge_reference.current(knowledge_reference.OUTLINES)
    if _built is not None and _built[0] == now.sha256:
        return _built
    doc = now.document
    part_of, held = dict(doc.get("part_of", {})), dict(doc["outlines"])
    for part, whole in part_of.items():
        held[whole] = [*held.get(whole, []), *held.get(part, [])]
    out: Boxed = {}
    for code, polygons in held.items():
        boxed = []
        for polygon in polygons:
            lons = [point[0] for point in polygon[0]]
            lats = [point[1] for point in polygon[0]]
            boxed.append(((min(lons), min(lats), max(lons), max(lats)), polygon))
        out[code] = boxed
    as_bytes = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    _built = (now.sha256, out, part_of, list(doc.get("also_of", [])), as_bytes)
    return _built


def _all() -> Boxed:
    """Every outline for telling where a point is, each polygon with the box around it (west,
    south, east, north)."""
    return _held()[1]


def document() -> bytes:
    """The outlines as they are kept, with what they are and where they are from: the same for
    everybody, and changed only when a new version of the list is loaded."""
    return _held()[4]


def codes() -> list[str]:
    """The codes an outline is kept for."""
    return sorted(_all())


def has(code: str) -> bool:
    """Whether an outline is kept for the country."""
    return code in _all()


def _in_ring(ring: Ring, lat: float, lon: float) -> bool:
    """Whether the point is inside the ring: a line from it to the east crosses the ring's edge
    an odd number of times."""
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > lat) != (y2 > lat) and lon < x1 + (lat - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _in_polygon(polygon: Polygon, lat: float, lon: float) -> bool:
    """Inside its outer edge, and in none of its holes."""
    return _in_ring(polygon[0], lat, lon) and not any(_in_ring(h, lat, lon) for h in polygon[1:])


def _within(
    held: list[tuple[tuple[float, float, float, float], Polygon]], lat: float, lon: float
) -> bool:
    return any(
        west <= lon <= east and south <= lat <= north and _in_polygon(polygon, lat, lon)
        for (west, south, east, north), polygon in held
    )


def inside(code: str, lat: float, lon: float) -> Optional[bool]:
    """Whether the point lies inside the country's outline; None when no outline is kept for
    it, which is not "outside"."""
    held = _all().get(code)
    if held is None:
        return None
    if _within(held, lat, lon):
        return True
    return any(
        code == other
        and west <= lon <= east
        and south <= lat <= north
        and _within(_all().get(drawn_with, []), lat, lon)
        for other, drawn_with, (west, south, east, north) in _held()[3]
    )


def country_at(lat: float, lon: float) -> Optional[str]:
    """The country whose outline holds the point, or None: at sea, or where no outline is kept.
    Of land that is told to two countries, the one the outlines' source draws it with."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    for code, held in _all().items():
        if code not in _held()[2] and _within(held, lat, lon):
            return code
    return None
