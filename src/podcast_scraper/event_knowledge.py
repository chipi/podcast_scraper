"""Events other than attacks that can hurt those who depend on what they strike: a shortage, and
what is to come: a disaster, a new rule (RFC-151). In the shape of a vocabulary, as
``security_knowledge`` is.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

from podcast_scraper.knowledge_data import (
    DatasetSpec,
    Link,
    Reader,
    Release,
    Thing,
    UnreadableDataset,
)
from podcast_scraper.knowledge_types import LinkType, REFERENCE, ThingType

name = "event"
_REFERENCE = frozenset({REFERENCE})

_THINGS = (
    ThingType(
        name="event.shortage",
        label="Shortage",
        plural="Shortages",
        definition="A publisher says that there is too little of a product to meet the need.",
        is_not="A high price, or one company that stops making it while others go on.",
        same_when="It is of the same product, by the same publisher.",
        origins=_REFERENCE,
        examples=(
            "Shortage of Lidocaine Hydrochloride Injection (FDA)",
            "Shortage of Methotrexate Sodium Injection (FDA)",
        ),
        counter_examples=("A recall of one batch",),
        event=True,
    ),
)

_LINKS = (
    LinkType(
        name="event.short_of",
        label="is a shortage of",
        inverse_label="is short",
        edge_class="structural",
        definition="The publisher names the product that is short.",
        is_not="That any one user has run out.",
        origins=_REFERENCE,
        from_kinds=frozenset({"event.shortage"}),
        to_kinds=frozenset({"product"}),
        strikes=True,
    ),
)


def thing_types() -> Sequence[ThingType]:
    """The kinds of events."""
    return _THINGS


def link_types() -> Sequence[LinkType]:
    """The links from an event to what it strikes."""
    return _LINKS


def _text(value: Any, most: int = 2000) -> str:
    return " ".join(str(value or "").split())[:most]


def _day(value: Any) -> str:
    """``12/16/2026`` as ``2026-12-16``; anything else as nothing."""
    found = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", str(value or "").strip())
    return f"{found[3]}-{found[1]}-{found[2]}" if found else ""


#: Substances that everybody names without meaning a medicine: as another name of one, each would
#: make whoever needs water a user of sterile water for injection.
_EVERYDAY = frozenset(
    "water alcohol oxygen nitrogen salt sugar sodium potassium calcium magnesium zinc iron iodine "
    "dextrose glucose".split()
)

#: How many answers openFDA gives at once, and how many pages are read at most.
_FDA_PAGE, _FDA_PAGES = 1000, 10


def gather_fda(fetch: Callable[..., bytes], spec: DatasetSpec) -> bytes:
    """All pages of the list as one document, without the time of the answer, which changes with
    every request."""
    rows: list[Any] = []
    for page in range(_FDA_PAGES):
        address = f"{spec.url}&skip={page * _FDA_PAGE}" if page else spec.url
        try:
            doc = json.loads(fetch(address))
            rows += doc["results"]
            total = int(doc["meta"]["results"]["total"])
        except (ValueError, KeyError, TypeError) as exc:
            raise UnreadableDataset(f"not openFDA's list of shortages: {exc!r}") from exc
        if len(rows) >= total:
            return json.dumps({"results": rows, "total": total}, sort_keys=True).encode()
    raise UnreadableDataset(f"openFDA lists {total} shortages, more than are read")


def read_fda(raw: bytes) -> Release:
    """One shortage a medicine, from FDA's rows of single packages: who makes it and since when,
    why it is short, and how many of the packages can still be had."""
    try:
        doc = json.loads(raw)
        rows = doc["results"]
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not openFDA's list of shortages: {exc!r}") from exc
    if "total" in doc and len(rows) != doc["total"]:
        raise UnreadableDataset(f"{len(rows)} of {doc['total']} rows: not the whole list")
    by_drug: dict[str, list[Mapping[str, Any]]] = {}
    skipped: Counter[str] = Counter()
    for row in rows:
        drug = _text(row.get("generic_name"))
        if row.get("status") != "Current":
            skipped["row that is not a current shortage"] += 1
        elif not drug:
            skipped["row without a medicine"] += 1
        else:
            by_drug.setdefault(drug.casefold(), []).append(row)
    if not by_drug:
        raise UnreadableDataset("the list holds no current shortage")
    things: list[Thing] = []
    links: list[Link] = []
    firms: dict[str, Thing] = {}
    latest = ""
    for key, packages in sorted(by_drug.items()):
        label = _text(packages[0]["generic_name"])
        brands = {
            _text(b).title()
            for p in packages
            for b in (p.get("openfda") or {}).get("brand_name") or ()
        }
        substances = {
            _text(s).title()
            for p in packages
            for s in (p.get("openfda") or {}).get("substance_name") or ()
        }
        makers = {_text(p.get("company_name")) for p in packages} - {""}
        reasons = Counter(
            _text(p.get("shortage_reason")) for p in packages if p.get("shortage_reason")
        )
        since = min(
            filter(None, (_day(p.get("initial_posting_date")) for p in packages)), default=""
        )
        updated = max((_day(p.get("update_date")) for p in packages), default="")
        latest = max(latest, updated)
        gone = sum(_text(p.get("availability")).casefold() == "unavailable" for p in packages)
        fields = {t for p in packages for t in p.get("therapeutic_category") or ()}
        things.append(
            Thing(
                key=key,
                scheme="fda-drug",
                kind="product",
                label=label,
                props=_kept(
                    {
                        "aliases": sorted(
                            n
                            for n in (brands | substances) - {label}
                            if n.casefold() not in _EVERYDAY
                        )[:20],
                        "used_in": sorted(fields)[:10],
                    }
                ),
            )
        )
        why = "; ".join(r for r, _n in reasons.most_common(3))
        things.append(
            Thing(
                key=f"shortage|{key}",
                scheme="fda-drug",
                kind="event.shortage",
                label=f"Shortage of {label}",
                props=_kept(
                    {
                        "description": f"{gone} of {len(packages)} packages cannot be had, from "
                        f"{len(makers)} compan{'y' if len(makers) == 1 else 'ies'}."
                        + (f" Reasons given: {why}." if why else ""),
                        "since": since,
                        "known_on": since,
                        "updated_on": updated,
                        "url": "https://www.accessdata.fda.gov/scripts/drugshortages/",
                    }
                ),
            )
        )
        for maker in sorted(makers):
            firm = f"firm|{maker.casefold()}"
            firms.setdefault(firm, Thing(key=firm, scheme="fda-drug", kind="company", label=maker))
            links.append(Link(key=f"{firm}|makes|{key}", type="makes", from_key=firm, to_key=key))
        links.append(
            Link(
                key=f"shortage|{key}|of",
                type="event.short_of",
                from_key=f"shortage|{key}",
                to_key=key,
            )
        )
    when = datetime.strptime(latest, "%Y-%m-%d").replace(tzinfo=timezone.utc) if latest else None
    return Release(latest or "undated", when, (*things, *firms.values()), tuple(links), skipped)


def _kept(props: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in props.items() if v}


dataset_readers: Mapping[str, Reader] = {
    "fda-shortages": Reader(read=read_fda, gather=gather_fda),
}
