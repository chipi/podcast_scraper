"""What concerns the assets of the inventory: the conditions and events that shown catalogues
state of the entries the assets mean, held against each asset's version.

Worked out when asked, from the inventory in its plane and the catalogues in the corpus, joined
here in code: no statement reads both. Nothing is stored but a person's answers, and nothing is
guessed: an asset means a catalogue entry by its identifier or because a person picked it.
"""

from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.engine import Connection

from podcast_scraper import version_ranges as vr
from podcast_scraper.assets import store
from podcast_scraper.assets.tables import BY_IDENTIFIER, PICKED
from podcast_scraper.db import exposure, knowledge

#: How a finding stands, the one to look at first first. An asset whose version is outside every
#: stated range has no finding: it is counted.
LEVELS = ("affected_by_version", "version_unknown", "versions_not_stated", "check_by_hand")
#: The answers that leave a finding open.
OPEN = (None, "affected", "under_investigation")
MAX_SHOWN_RANGES = 8

_NO_IDENTIFIER = "it has no identifier, and no catalogue entry was picked for it"
_NOT_LISTED = "no catalogue that is loaded and shown lists its identifier"
_GONE = "the entry picked for it is no longer in a catalogue that is shown"


def _level(asset: dict[str, Any], hit: dict[str, Any]) -> Optional[str]:
    """How the asset's version stands against what the source states, or None when it is outside
    every stated range."""
    if not hit["versions"] and not hit["every_version"]:
        return "versions_not_stated"
    where = vr.compare(asset["version"], hit["versions"], every_version=hit["every_version"])
    return {
        vr.INSIDE: "affected_by_version",
        vr.UNKNOWN: "version_unknown",
        vr.CANNOT_COMPARE: "check_by_hand",
    }.get(where)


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
    asset: dict[str, Any], entry: dict[str, Any], hit: dict[str, Any], level: str
) -> dict[str, Any]:
    version = asset["version"]
    fixed = (
        vr.fixed_in(version, hit["versions"])
        if level == "affected_by_version"
        else sorted({str(r["to_excluding"]) for r in hit["versions"] if r.get("to_excluding")})
    )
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
        "stated_versions": hit["versions"][:MAX_SHOWN_RANGES],
        "more_versions": max(0, len(hit["versions"]) - MAX_SHOWN_RANGES),
        "every_version": hit["every_version"],
        # What the source names beside the product, when it states the fault only together.
        "only_with": hit["only_with"],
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


def findings(app: Connection, corpus: Connection) -> dict[str, Any]:
    """The inventory held against the catalogues: each asset with the entry it means, those that
    mean none and why, and the findings, the ones to look at first first."""
    held = store.listed(app)
    matched = _matches(held, corpus)
    bearing = exposure.bearing_on(corpus, {entry["id"] for entry in matched.values()})
    found: list[dict[str, Any]] = []
    outside = 0
    for asset in held:
        entry = matched.get(asset["id"])
        if entry is None:
            continue
        for hit in bearing.get(entry["id"], []):
            level = _level(asset, hit)
            if level is None:
                outside += 1
            else:
                found.append(_finding(asset, entry, hit, level))
    found.sort(key=lambda f: f["subject"]["label"])
    found.sort(key=lambda f: f["subject"]["known_on"] or "", reverse=True)
    found.sort(key=lambda f: LEVELS.index(f["level"]))
    return {
        "assets": [
            {
                **{k: asset[k] for k in ("id", "name", "version", "cpe", "note")},
                "matched": (
                    {k: matched[asset["id"]][k] for k in ("id", "label", "how")}
                    if asset["id"] in matched
                    else None
                ),
                "not_watched": None if asset["id"] in matched else _why_not(asset),
            }
            for asset in held
        ],
        "findings": found,
        "open": sum((f["status"] or {}).get("status") in OPEN for f in found),
        "not_affected_by_version": outside,
    }
