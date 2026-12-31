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
        "outside": outside,
        "reached_by": reached,
        "not_affected_by_version": len(outside),
    }
