"""What concerns the assets of the inventory: the conditions and events that shown catalogues
state of the entries the assets mean, held against each asset's version.

Worked out when asked, from the inventory in its plane and the catalogues in the corpus, joined
here in code: no statement reads both. Nothing is stored but a person's answers, and nothing is
guessed: an asset means a catalogue entry by its identifier or because a person picked it.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy.engine import Connection

from podcast_scraper import countries, version_ranges as vr
from podcast_scraper.assets import store
from podcast_scraper.assets.tables import BY_IDENTIFIER, PICKED, SITE, SOFTWARE
from podcast_scraper.db import exposure, knowledge

#: How a finding stands, the one to look at first first. An asset whose version is outside every
#: stated range has no finding: it is counted.
LEVELS = (
    "affected_by_version",
    "version_unknown",
    "versions_not_stated",
    "check_by_hand",
    # Of a place: an event whose source gives a point near it, and one whose source names its
    # country and no more.
    "near_stated_point",
    "in_named_country",
)
#: How near the point a source gives for an event a place is, to be told of it whatever country
#: the source names. Ours, not a source's: no source says how far an event reached.
WATCH_KM = 300
#: The answers that leave a finding open.
OPEN = (None, "affected", "under_investigation")
MAX_SHOWN_RANGES = 8

_NO_IDENTIFIER = "it has no identifier, and no catalogue entry was picked for it"
_NOT_LISTED = "no catalogue that is loaded and shown lists its identifier"
_GONE = "the entry picked for it is no longer in a catalogue that is shown"
_SHOWN = ("id", "kind", "name", "version", "cpe", "note", "country", "lat", "lon")
_NO_PLACES = "no catalogue of events by place is loaded and shown"
#: What a finding says of versions, when it is not about a version at all.
_NO_VERSIONS: dict[str, Any] = {
    "fixed_in": [],
    "stated_versions": [],
    "more_versions": 0,
    "every_version": False,
    "only_with": [],
    "only_for": [],
    "conditions_vary": False,
    "truncated": False,
}
#: What a finding says of a place, when it is about software.
_NO_PLACE: dict[str, Any] = {
    "distance_km": None,
    "country_named": None,
    "watch_km": None,
    "worked_out": "",
}


_LEVEL_OF = {
    vr.INSIDE: "affected_by_version",
    vr.UNKNOWN: "version_unknown",
    vr.NOT_STATED: "versions_not_stated",
    vr.CANNOT_COMPARE: "check_by_hand",
}
_BOUNDS = ("from", "from_excluding", "to", "to_excluding", "exact", "update", "only_for")


def _level(asset: dict[str, Any], hit: dict[str, Any]) -> tuple[Optional[str], list[Any]]:
    """How the asset's version stands against what the source states, with the stated ranges
    that decide it. No level when the version is outside everything the source states."""
    where, deciding = vr.stand(asset["version"], hit["versions"], truncated=hit["truncated"])
    return _LEVEL_OF.get(where), deciding


def _in_words(stated: dict[str, Any]) -> dict[str, str]:
    """One stated range for whoever shows it: every value as text."""
    out = {k: str(stated[k]) for k in _BOUNDS if stated.get(k)}
    out.update({k: "yes" for k in ("any", "unstated") if stated.get(k)})
    if stated.get("only_with"):
        out["only_with"] = ", ".join(str(name) for name in stated["only_with"])
    return out


def _matches(held: list[dict[str, Any]], corpus: Connection) -> dict[int, dict[str, Any]]:
    """The catalogue entry each asset means, by asset id: the one a person picked, else the one
    its identifier names. An asset that means none is not in the answer."""
    picked = knowledge.named(corpus, [a["matched_id"] for a in held if a["matched_id"]])
    wanted = {store.product_identifier(a["cpe"]) for a in held if a["cpe"] and not a["matched_id"]}
    by_identifier = knowledge.by_identifier(corpus, "cpe", wanted)
    out: dict[int, dict[str, Any]] = {}
    for asset in held:
        if asset["matched_id"]:
            entry = picked.get(asset["matched_id"])
            if entry is not None:
                out[asset["id"]] = {**entry, "how": PICKED, "by": asset["matched_by"]}
        else:
            entry = by_identifier.get(store.product_identifier(asset["cpe"]))
            if entry is not None:
                out[asset["id"]] = {**entry, "how": BY_IDENTIFIER, "by": None}
    return out


def _why_not(asset: dict[str, Any]) -> str:
    if asset["matched_id"]:
        return _GONE
    return _NOT_LISTED if store.product_identifier(asset["cpe"]) else _NO_IDENTIFIER


def _finding(
    asset: dict[str, Any],
    entry: dict[str, Any],
    hit: dict[str, Any],
    level: str,
    deciding: list[Any],
) -> dict[str, Any]:
    version = asset["version"]
    fixed = (
        vr.fixed_in(version, hit["versions"], truncated=hit["truncated"])
        if level == "affected_by_version"
        else sorted({str(r["to_excluding"]) for r in hit["versions"] if r.get("to_excluding")})
    )
    only_with, only_for = vr.conditions(deciding)
    # The ranges that decide come first: they are what the level rests on.
    stated = deciding + [r for r in hit["versions"] if r not in deciding]
    how = (
        f"picked by {entry['by']}"
        if entry["how"] == PICKED
        else f"by its identifier, {store.product_identifier(asset['cpe'])}"
    )
    return {
        "id": f"{asset['id']}|{hit['id']}",
        "asset": {"id": asset["id"], "name": asset["name"], "version": version},
        "matched": {"id": entry["id"], "label": entry["label"], "how": entry["how"]},
        "subject": {
            "id": hit["id"],
            "label": hit["label"],
            "entity_type": hit["entity_type"],
            "number": hit["number"],
            "known_on": hit["known_on"],
            "known_as": hit["known_as"],
            "action": hit["action"],
            "url": hit["url"],
        },
        "level": level,
        "fixed_in": fixed[:MAX_SHOWN_RANGES],
        "stated_versions": [_in_words(r) for r in stated[:MAX_SHOWN_RANGES]],
        "more_versions": max(0, len(stated) - MAX_SHOWN_RANGES),
        "every_version": any(r.get("any") for r in deciding),
        # What the ranges that decide are stated only together with, and only for.
        "only_with": only_with,
        "only_for": only_for,
        # Every deciding range has a condition and they share none: the ranges say which.
        "conditions_vary": vr.conditions_vary(deciding),
        # The source's statement was cut when it was read: more ranges than are kept.
        "truncated": hit["truncated"],
        **_NO_PLACE,
        # From what is yours to what a catalogue states, each step with who says it.
        "path": [
            {
                "from": f"{asset['name']} {version}".strip(),
                "relationship": "is matched to",
                "to": entry["label"],
                "sources": [{"dataset": "Your inventory", "version": how, "released_at": None}],
            },
            {
                "from": hit["label"],
                "relationship": hit["relationship"],
                "to": hit["on"],
                "sources": hit["sources"],
            },
        ],
        "status": asset["statuses"].get(hit["id"]),
    }


def _distance(a: tuple[float, float], b: tuple[float, float]) -> int:
    """The kilometres between two points on the globe, each a latitude and a longitude."""
    lat_a, lon_a, lat_b, lon_b = (math.radians(v) for v in (*a, *b))
    half = (
        math.sin((lat_b - lat_a) / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin((lon_b - lon_a) / 2) ** 2
    )
    return round(2 * 6371.0088 * math.asin(math.sqrt(half)))


def _written(point: tuple[float, float]) -> str:
    return f"{point[0]:.4f}, {point[1]:.4f}"


def _of_place(
    site: dict[str, Any], event: dict[str, Any], named: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """The finding of a place about an event, or None when nothing ties them: the event's source
    names the place's country (``named`` is that statement), or gives a point within
    :data:`WATCH_KM` of the place. What is stated and what is worked out are kept apart: the
    distance is ours, and no source says how far the event reached."""
    country = countries.NAMES[site["country"]]
    at = (site["lat"], site["lon"]) if site["lat"] is not None else None
    far = _distance(at, event["where"]) if at and event["where"] else None
    near = far is not None and far <= WATCH_KM
    if named is None and not near:
        return None
    mine = [{"dataset": "Your inventory", "version": "as you recorded it", "released_at": None}]
    path = []
    if far is not None:
        path += [
            {
                "from": site["name"],
                "relationship": "is at",
                "to": f"{_written(at)} ({country})" if at else country,
                "sources": mine,
            },
            {
                "from": event["label"],
                "relationship": "is at",
                "to": _written(event["where"]),
                "sources": event["sources"],
            },
        ]
    else:
        path.append({"from": site["name"], "relationship": "is in", "to": country, "sources": mine})
    if named is not None:
        path.append(
            {
                "from": event["label"],
                "relationship": named["relationship"],
                "to": country,
                "sources": named["sources"],
            }
        )
    return {
        "id": f"{site['id']}|{event['id']}",
        "asset": {"id": site["id"], "name": site["name"], "version": ""},
        "matched": _country_of(site),
        "subject": {
            k: event[k]
            for k in (
                "id",
                "label",
                "entity_type",
                "number",
                "known_on",
                "known_as",
                "action",
                "url",
            )
        },
        "level": "near_stated_point" if near else "in_named_country",
        **_NO_VERSIONS,
        "distance_km": far,
        "country_named": named is not None,
        "watch_km": WATCH_KM,
        "worked_out": "the distance between the two points" if far is not None else "",
        "path": path,
        "status": site["statuses"].get(event["id"]),
    }


def _country_of(site: dict[str, Any]) -> dict[str, str]:
    code = site["country"]
    return {"id": f"object:iso3166:{code}", "label": countries.NAMES[code], "how": BY_IDENTIFIER}


def _over(event: dict[str, Any], today: str) -> bool:
    """Whether the event's source says it no longer matters: it does through the day it names."""
    return bool(event["matters_until"]) and event["matters_until"] < today


def _places(
    sites: list[dict[str, Any]], corpus: Connection
) -> tuple[list[dict[str, Any]], int, bool]:
    """The findings of the places; how many more events would concern a place had their sources
    not said that they no longer matter; and whether any catalogue states events by place."""
    if not sites:
        return [], 0, False
    today = datetime.now(timezone.utc).date().isoformat()
    by_country = exposure.bearing_on(corpus, {_country_of(s)["id"] for s in sites})
    points = exposure.events_at_a_point(corpus)
    found: list[dict[str, Any]] = []
    over: set[str] = set()
    for site in sites:
        named = {hit["id"]: hit for hit in by_country.get(_country_of(site)["id"], [])}
        # Each event once: as its source names the country, and else by its point alone.
        events = {**{e["id"]: e for e in points}, **named}
        for event in events.values():
            finding = _of_place(site, event, named.get(event["id"]))
            if finding is None:
                continue
            if _over(event, today):
                over.add(event["id"])
            else:
                found.append(finding)
    return found, len(over), bool(points) or exposure.states_countries(corpus)


def findings(app: Connection, corpus: Connection) -> dict[str, Any]:
    """The inventory held against the catalogues: each asset with the entry it means, those that
    mean none and why, and the findings, the ones to look at first first."""
    every = store.listed(app)
    held = [a for a in every if a["kind"] == SOFTWARE]
    sites = [a for a in every if a["kind"] == SITE]
    matched = _matches(held, corpus)
    bearing = exposure.bearing_on(corpus, {entry["id"] for entry in matched.values()})
    found: list[dict[str, Any]] = []
    # What a source states of an asset's product in versions that are not the asset's.
    outside: list[dict[str, Any]] = []
    for asset in held:
        entry = matched.get(asset["id"])
        if entry is None:
            continue
        for hit in bearing.get(entry["id"], []):
            level, deciding = _level(asset, hit)
            if level is None:
                mine = {k: asset[k] for k in ("id", "name", "version")}
                outside.append({"asset": mine, "subject_id": hit["id"]})
            else:
                found.append(_finding(asset, entry, hit, level, deciding))
    # The events that a catalogue states of what a finding is about, in the catalogue's own
    # word: a campaign that "targets" a vulnerability. Named beside the finding, and no more.
    reached = [
        {**event, "through": subject}
        # Of what an asset's product has, whether or not it reaches the asset's version: an
        # event's page can then say "not reached", where it would say "not matched".
        for subject, events in exposure.events_stated_of(
            corpus, {f["subject"]["id"] for f in found} | {o["subject_id"] for o in outside}
        ).items()
        for event in events
    ]
    reached.sort(key=lambda r: (r["known_on"] or "", r["label"], r["through"]), reverse=True)
    of_places, over, watched = _places(sites, corpus)
    found += of_places
    found.sort(key=lambda f: f["distance_km"] if f["distance_km"] is not None else 10**6)
    found.sort(key=lambda f: f["subject"]["label"])
    found.sort(key=lambda f: f["subject"]["known_on"] or "", reverse=True)
    found.sort(key=lambda f: LEVELS.index(f["level"]))
    return {
        "assets": [
            {
                **{k: asset[k] for k in _SHOWN},
                "matched": (
                    _country_of(asset)
                    if asset["kind"] == SITE
                    else (
                        {k: matched[asset["id"]][k] for k in ("id", "label", "how")}
                        if asset["id"] in matched
                        else None
                    )
                ),
                "not_watched": (
                    (None if watched else _NO_PLACES)
                    if asset["kind"] == SITE
                    else (None if asset["id"] in matched else _why_not(asset))
                ),
            }
            for asset in every
        ],
        "findings": found,
        "open": sum((f["status"] or {}).get("status") in OPEN for f in found),
        "outside": outside,
        "reached_by": reached,
        "not_affected_by_version": len(outside),
        # Events that would concern a place, had their sources not said they no longer matter.
        "over": over,
    }
