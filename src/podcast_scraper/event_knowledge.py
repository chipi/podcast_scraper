"""Events other than attacks that can hurt those who depend on what they strike: a shortage, a
disaster, a new rule on trade. In the shape of a vocabulary, as
``security_knowledge`` is.
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Mapping, Sequence

from podcast_scraper.countries import named_in, NAMES
from podcast_scraper.extensions import Extension
from podcast_scraper.knowledge_data import (
    DatasetSpec,
    Entity,
    Reader,
    Relationship,
    Release,
    Rows,
    UnreadableDataset,
)
from podcast_scraper.knowledge_types import (
    CompetencyQuestion,
    EntityType,
    REFERENCE,
    RelationshipType,
)

name = "event"
#: The version of this module's types. Stored with every release.
version = "1"
_REFERENCE = frozenset({REFERENCE})

_THINGS = (
    EntityType(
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
        # A state that lasts, with a period: not something that happens once.
        core="condition",
    ),
    EntityType(
        name="event.disaster",
        label="Disaster",
        plural="Disasters",
        definition="An earthquake, flood, drought, storm, fire or eruption that its publisher "
        "rates as able to do harm.",
        is_not="Bad weather, or an event far from people that nobody rates.",
        same_when="The publisher's number for the event is the same.",
        origins=_REFERENCE,
        examples=(
            "M 7.1 earthquake, East of Hokkaido, Japan (USGS, December 2026)",
            "Drought, South-East Asia-2026 (GDACS)",
        ),
        counter_examples=("Shortage of lidocaine",),
        core="event",
    ),
    EntityType(
        name="event.rule",
        label="Trade rule",
        plural="Trade rules",
        definition="A rule of a government that limits or frees what may be sold to whom.",
        is_not="A proposal, a speech, or the correction of a misprint.",
        same_when="The publisher's document number is the same.",
        origins=_REFERENCE,
        examples=(
            "Implementation of Certain Controls on Critical Quantum and Semiconductor Technologies "
            "(BIS, 2026-12-15)",
            "Additions and Revisions to the Entity List (BIS, 2026-12-22)",
        ),
        counter_examples=("A company's own ban on a customer",),
        core="event",
    ),
)

_LINKS = (
    RelationshipType(
        name="event.short_of",
        label="is a shortage of",
        inverse_label="is affected by the shortage",
        edge_class="structural",
        definition="The publisher names the product that is short.",
        is_not="That any one user has run out.",
        origins=_REFERENCE,
        from_types=frozenset({"event.shortage"}),
        to_types=frozenset({"product"}),
        core="has_condition",
        inverse=True,
    ),
    RelationshipType(
        name="event.hit",
        label="struck",
        inverse_label="was struck by",
        edge_class="structural",
        definition="The publisher names the country that the disaster struck.",
        is_not="That all of the country was struck.",
        origins=_REFERENCE,
        from_types=frozenset({"event.disaster"}),
        to_types=frozenset({"country"}),
        core="affects",
    ),
    RelationshipType(
        name="event.limits",
        label="sets rules for",
        inverse_label="is under the rule",
        edge_class="structural",
        definition="The rule's title names the goods, or its title or summary the country.",
        is_not="That all trade in it is forbidden: a rule may also free it.",
        origins=_REFERENCE,
        from_types=frozenset({"event.rule"}),
        to_types=frozenset({"product", "country"}),
        # A restriction is on goods and a destination together, which one relationship to either
        # cannot say (the ontology design, the walk's fifth case): to be remodelled with its
        # vertical. Until then the rule is read as affecting each.
        core="affects",
    ),
)


#: What this vocabulary must answer on an empty platform from its public sources, with no model.
#: tests/unit/podcast_scraper/db/test_competency_event.py proves each closed one on a fixture.
competency_questions = (
    CompetencyQuestion(
        1,
        "Which countries did this disaster strike?",
        True,
        test="test_1_which_countries_a_disaster_struck",
    ),
    CompetencyQuestion(
        2,
        "What is in shortage, and who makes it?",
        True,
        test="test_2_what_is_short_and_who_makes_it",
    ),
    CompetencyQuestion(
        3,
        "What does this trade rule set rules for?",
        True,
        test="test_3_what_a_trade_rule_sets_rules_for",
    ),
    CompetencyQuestion(
        4,
        "Who depends on what was struck, is short, or is under a rule?",
        False,
        gap="No public source states who depends on what. It comes from an installation's own "
        "records, or from a report whose reading is attested.",
    ),
    CompetencyQuestion(
        5,
        "Which places, finer than a country, did a disaster strike?",
        False,
        gap="The sources are read to the country only: areas and sites are not loaded.",
    ),
)


def entity_types() -> Sequence[EntityType]:
    """The kinds of events."""
    return _THINGS


def relationship_types() -> Sequence[RelationshipType]:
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
    rows_read = Rows(skipped)
    for row in rows:
        with rows_read.one():
            drug = _text(row.get("generic_name"))
            if row.get("status") != "Current":
                skipped["row that is not a current shortage"] += 1
            elif not drug:
                skipped["row without a medicine"] += 1
            else:
                by_drug.setdefault(drug.casefold(), []).append(row)
    rows_read.check()
    if not by_drug:
        raise UnreadableDataset("the list holds no current shortage")
    things: list[Entity] = []
    links: list[Relationship] = []
    firms: dict[str, Entity] = {}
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
            Entity(
                key=key,
                scheme="fda-drug",
                entity_type="product",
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
            Entity(
                key=f"shortage|{key}",
                scheme="fda-drug",
                entity_type="event.shortage",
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
            firms.setdefault(
                firm, Entity(key=firm, scheme="fda-drug", entity_type="company", label=maker)
            )
            links.append(
                Relationship(key=f"{firm}|makes|{key}", type="makes", from_key=firm, to_key=key)
            )
        links.append(
            Relationship(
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


def _country(code: str) -> Entity:
    return Entity(key=code, scheme="iso3166", entity_type="country", label=NAMES[code])


def _struck(event: str, link: str, things: Sequence[Entity]) -> list[Relationship]:
    return [
        Relationship(key=f"{event}|{link}|{t.key}", type=link, from_key=event, to_key=t.key)
        for t in things
    ]


def _release(
    day: str, events: Sequence[tuple[Entity, str, Sequence[Entity]]], skipped: Any
) -> Release:
    """A release of events, each with the kind of link to what it struck."""
    things: dict[str, Entity] = {}
    links: list[Relationship] = []
    for event, link, struck in events:
        things[event.key] = event
        things |= {t.key: t for t in struck}
        links += _struck(event.key, link, struck)
    when = datetime.fromisoformat(day).replace(tzinfo=timezone.utc) if day else None
    return Release(day or "none", when, tuple(things.values()), tuple(links), skipped)


#: From here on an earthquake counts by its size alone, and below it by the damage expected.
STRONG = 6.0
_DAMAGE = ("yellow", "orange", "red")
_US_STATES = ("Alaska", "California", "Hawaii", "Idaho", "Montana", "Nevada", "Oregon", "Utah")


def gather_usgs(fetch: Callable[..., bytes], spec: DatasetSpec) -> bytes:
    """The earthquakes that count, without the time of the answer and the numbers that are worked
    out again every few minutes."""
    try:
        rows = json.loads(fetch(spec.url))["features"]
        kept = []
        for row in rows:
            p, where = row["properties"], row["geometry"]["coordinates"]
            strong = p["type"] == "earthquake" and float(p["mag"] or 0) >= STRONG
            if strong or p.get("alert") in _DAMAGE:
                known = {k: p.get(k) for k in ("mag", "place", "time", "url", "alert", "tsunami")}
                kept.append({"id": row["id"], **known, "where": where[:2]})
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not USGS's list of earthquakes: {exc!r}") from exc
    return json.dumps(sorted(kept, key=lambda k: k["id"]), sort_keys=True).encode()


def read_usgs(raw: bytes) -> Release:
    """Strong or harmful earthquakes, each with the country its place names. One in the open sea
    names none."""
    events, latest = [], ""
    skipped: Counter[str] = Counter()
    try:
        rows = list(json.loads(raw))
    except (ValueError, TypeError) as exc:
        raise UnreadableDataset(f"not USGS's list of earthquakes: {exc!r}") from exc
    rows_read = Rows(skipped)
    for row in rows:
        with rows_read.one():
            day = datetime.fromtimestamp(row["time"] / 1000, timezone.utc).date().isoformat()
            latest = max(latest, day)
            place = _text(row["place"])
            codes = named_in(place) or (["USA"] if place.endswith(_US_STATES) else [])
            if "GEO" in codes and float(row["where"][0]) < 0:
                # "Georgia" is a country and a state of the United States. The source's own
                # point tells them apart: the country lies east of Greenwich.
                codes = ["USA" if code == "GEO" else code for code in codes]
            props = {
                "description": f"Magnitude {row['mag']}. "
                + (f"Expected damage: {row['alert']}. " if row["alert"] else "")
                + ("A tsunami was possible." if row["tsunami"] else ""),
                "known_on": day,
                "url": row["url"],
                "where": row["where"],
            }
            label = f"M {row['mag']} earthquake, {place or 'place unknown'}"
            event = Entity(row["id"], "usgs", "event.disaster", label, _kept(props))
            events.append((event, "event.hit", [_country(c) for c in codes]))
    rows_read.check()
    return _release(latest, events, skipped)


_GDACS = {
    "EQ": "Earthquake",
    "TC": "Tropical storm",
    "FL": "Flood",
    "VO": "Eruption",
    "DR": "Drought",
    "WF": "Wildfire",
}


def read_gdacs(raw: bytes) -> Release:
    """What GDACS rates orange or red, each with the countries it names."""
    text = raw.decode("utf-8", errors="replace")
    items = re.findall(r"<item>.*?</item>", text, re.DOTALL)
    if "gdacs" not in text or not items:
        raise UnreadableDataset("not GDACS's list of disasters")
    skipped: Counter[str] = Counter()
    events, latest = [], ""

    def field(item: str, tag: str) -> str:
        found = re.search(rf"<gdacs:{tag}\b[^>]*>(.*?)</gdacs:{tag}>", item, re.DOTALL)
        return _text(html.unescape(found[1])) if found else ""

    rows_read = Rows(skipped)
    for item in items:
        with rows_read.one():
            level, number = field(item, "alertlevel"), field(item, "eventid")
            if level not in ("Orange", "Red"):
                skipped["event rated green"] += 1
                continue
            what = _GDACS.get(field(item, "eventtype"))
            if what is None or not number:
                skipped["event of an unknown type"] += 1
                continue
            start, end = _rfc_day(field(item, "fromdate")), _rfc_day(field(item, "todate"))
            latest = max(latest, end or start)
            countries = field(item, "country")
            codes = named_in(countries)
            code = field(item, "iso3")
            if code in NAMES and code not in codes:
                codes.append(code)
            name = field(item, "eventname") or ", ".join(NAMES[c] for c in codes[:3]) or countries
            props = {
                "description": f"{field(item, 'severity')}. Rated {level.lower()}."
                + (
                    f" People near it: {field(item, 'population')}."
                    if field(item, "population")
                    else ""
                ),
                "known_on": start,
                "ended_on": end if field(item, "iscurrent") == "false" else "",
                "seen_until": end,
                "number": field(item, "glide"),
                # The point the feed gives for the event. For a drought or a storm it is one
                # point of a wide area, and the feed's "box" is only that point with four
                # degrees each way, so the box is not kept as an area.
                "where": _gdacs_point(item),
                "url": f"https://www.gdacs.org/report.aspx?eventid={number}"
                f"&eventtype={field(item, 'eventtype')}",
            }
            key = f"{field(item, 'eventtype')}{number}"
            event = Entity(key, "gdacs", "event.disaster", f"{what}, {name}", _kept(props))
            events.append((event, "event.hit", [_country(c) for c in codes]))
    rows_read.check()
    return _release(latest, events, skipped)


def _nhc_point(row: Mapping[str, Any]) -> list[float]:
    """Longitude and latitude of a storm, from the numbers its list gives; nothing without."""
    lon, lat = row.get("longitudeNumeric"), row.get("latitudeNumeric")
    if isinstance(lon, bool) or isinstance(lat, bool):
        return []
    if not isinstance(lon, (int, float)) or not isinstance(lat, (int, float)):
        return []
    return [float(lon), float(lat)] if -90 <= lat <= 90 and -180 <= lon <= 180 else []


def _gdacs_point(item: str) -> list[float]:
    """Longitude and latitude of an item, as maps write a point; nothing when it gives none."""
    found = [
        re.search(rf"<geo:{tag}>\s*(-?\d+(?:\.\d+)?)\s*</geo:{tag}>", item)
        for tag in ("long", "lat")
    ]
    if not all(found):
        return []
    lon, lat = (float(m[1]) for m in found if m)
    return [lon, lat] if -90 <= lat <= 90 and -180 <= lon <= 180 else []


def _rfc_day(text: str) -> str:
    try:
        return parsedate_to_datetime(text).date().isoformat()
    except (TypeError, ValueError):
        return ""


def read_nhc(raw: bytes) -> Release:
    """The tropical storms that are active near the Americas. Out of season there is none, and that
    is an answer. A storm names no country: it is at sea until a warning says otherwise."""
    try:
        storms = json.loads(raw)["activeStorms"]
        events: list[tuple[Entity, str, Sequence[Entity]]] = []
        latest = ""
        skipped: Counter[str] = Counter()
        rows_read = Rows(skipped)
        for row in storms:
            with rows_read.one():
                day = str(row["lastUpdate"])[:10]
                latest = max(latest, day)
                props = {
                    "description": f"{_text(row.get('classification'))} with winds of "
                    f"{_text(row.get('intensity'))} knots, last seen at "
                    f"{_text(row.get('latitude'))} {_text(row.get('longitude'))}.",
                    "known_on": day,
                    "url": _text((row.get("publicAdvisory") or {}).get("url")),
                    # Where the storm was last seen: a point on its way, not the way.
                    "where": _nhc_point(row),
                }
                label = f"Tropical storm {_text(row['name'])}, {day[:4]}"
                event = Entity(str(row["id"]), "nhc", "event.disaster", label, _kept(props))
                events.append((event, "event.hit", []))
        rows_read.check()
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not the hurricane center's list: {exc!r}") from exc
    return _release(latest, events, skipped)


#: Goods that rules name in their titles, with the words for them there and in other texts. A
#: rule's summary names many goods in passing, so only its title counts.
_GOODS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "semiconductors",
        "Semiconductors",
        r"semiconductor|integrated circuit|advanced computing",
        ("Computer chips", "Semiconductor chips", "Integrated circuits", "Microchips", "Chips"),
    ),
    ("critical-minerals", "Critical minerals", r"critical mineral|rare earth", ("Rare earths",)),
    ("polysilicon", "Polysilicon", r"polysilicon", ()),
    ("quantum", "Quantum technology", r"quantum", ("Quantum computers",)),
    ("drones", "Drones", r"\bdrones?\b|unmanned aircraft", ("Unmanned aircraft",)),
    ("firearms", "Firearms", r"firearm", ()),
)
_NO_RULE = re.compile(r"correct|notification|stay", re.IGNORECASE)


def read_bis(raw: bytes) -> Release:
    """The rules on what may be exported from the United States, each with the goods its title
    names and the countries its title or summary names."""
    try:
        rows = json.loads(raw)["results"]
        skipped: Counter[str] = Counter()
        events, latest = [], ""
        rows_read = Rows(skipped)
        for row in rows:
            with rows_read.one():
                title, summary = _text(row["title"]), _text(row.get("abstract"))
                if _NO_RULE.search(f"{row.get('action') or ''} {title.rpartition(';')[2]}"):
                    skipped["a correction, a stay or a notice"] += 1
                    continue
                day = str(row["publication_date"])
                latest = max(latest, day)
                struck = [
                    Entity(key, "goods", "product", label, _kept({"aliases": list(others)}))
                    for key, label, words, others in _GOODS
                    if re.search(words, title, re.IGNORECASE)
                ]
                struck += [_country(c) for c in named_in(f"{title}. {summary}") if c != "USA"]
                props = {
                    "description": summary,
                    "known_on": day,
                    "in_force_on": str(row.get("effective_on") or ""),
                    "number": row["document_number"],
                    "url": row["html_url"],
                }
                # Many rules have the same title: the day tells them apart.
                event = Entity(
                    row["document_number"], "us-fr", "event.rule", f"{title} ({day})", _kept(props)
                )
                events.append((event, "event.limits", struck))
        rows_read.check()
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not the Federal Register's list: {exc!r}") from exc
    if not events:
        raise UnreadableDataset("the list holds no rule")
    return _release(latest, events, skipped)


dataset_readers: Mapping[str, Reader] = {
    "fda-shortages": Reader(read=read_fda, gather=gather_fda),
    # 2: a place whose name holds a country's name is not taken for the country.
    "usgs-earthquakes": Reader(read=read_usgs, gather=gather_usgs, version="2"),
    # 2: an event keeps the point its item gives.
    "gdacs": Reader(read=read_gdacs, version="2"),
    # 2: a storm keeps the point it was last seen at.
    "nhc-storms": Reader(read=read_nhc, version="2"),
    "us-export-rules": Reader(read=read_bis),
}


EXTENSION = Extension(
    name=name,
    entity_types=entity_types,
    relationship_types=relationship_types,
    dataset_readers=dataset_readers,
    vocabulary_version=version,
    competency_questions=competency_questions,
)
