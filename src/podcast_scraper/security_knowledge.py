"""The security vocabulary, and the readers of STIX 2.1 bundles and of CISA's exploited list.

STIX is read by its standard, not by publisher: no code here names a catalogue except the list of
known datasets at the end. MITRE's own object types (``x-mitre-*``) are part of the vocabulary
because two of its catalogues use them.
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from podcast_scraper.knowledge_data import (
    DatasetSpec,
    Link,
    Reader,
    Release,
    Thing,
    UnreadableDataset,
)
from podcast_scraper.knowledge_types import LinkType, REFERENCE, ThingType

name = "security"

_REFERENCE = frozenset({REFERENCE})


def _kind(
    short: str, label: str, plural: str, definition: str, is_not: str, *examples: str, but: str
) -> ThingType:
    return ThingType(
        name=f"security.{short}",
        label=label,
        plural=plural,
        definition=definition,
        is_not=is_not,
        same_when="One dataset gives both the same permanent key, or two give the same number.",
        origins=_REFERENCE,
        examples=examples,
        counter_examples=(but,),
    )


_THINGS = (
    _kind(
        "technique",
        "Technique",
        "Techniques",
        "A way an attacker reaches a goal.",
        "A program that does it.",
        "T1190 Exploit Public-Facing Application",
        "T1486 Data Encrypted for Impact",
        but="Mimikatz, a tool",
    ),
    _kind(
        "tactic",
        "Tactic",
        "Tactics",
        "The goal an attacker's step serves.",
        "The way it is done.",
        "TA0001 Initial Access",
        "TA0040 Impact",
        but="Phishing, a technique",
    ),
    _kind(
        "malware",
        "Malware",
        "Malware",
        "A program written to do harm.",
        "An ordinary program used by an attacker.",
        "SUNBURST",
        "BlackCat",
        but="PsExec, a tool",
    ),
    _kind(
        "tool",
        "Tool",
        "Tools",
        "An ordinary program that attackers also use.",
        "A program written to do harm.",
        "Mimikatz",
        "AdFind",
        but="SUNBURST, malware",
    ),
    _kind(
        "group",
        "Threat group",
        "Threat groups",
        "People who attack together, as a publisher names them.",
        "One attack by them.",
        "APT29",
        "Scattered Spider",
        but="SolarWinds Compromise, a campaign",
    ),
    _kind(
        "campaign",
        "Campaign",
        "Campaigns",
        "A set of attacks over a period with one aim.",
        "The group behind it.",
        "SolarWinds Compromise",
        "3CX Supply Chain Attack",
        but="APT29, a group",
    ),
    _kind(
        "mitigation",
        "Mitigation",
        "Mitigations",
        "Something a defender does against a technique.",
        "A way to notice the technique.",
        "M1032 Multi-factor Authentication",
        "M1051 Update Software",
        but="A detection rule",
    ),
    _kind(
        "weakness",
        "Weakness",
        "Weaknesses",
        "A known fault in a product, with its public number.",
        "The attack that uses it.",
        "CVE-2023-34362",
        "CVE-2020-10148",
        but="T1190, a technique",
    ),
    _kind(
        "asset",
        "Asset",
        "Assets",
        "A class of equipment found in an industrial plant.",
        "One company's machine.",
        "Programmable Logic Controller (PLC)",
        "Human-Machine Interface (HMI)",
        but="The Colonial pipeline",
    ),
    _kind(
        "detection",
        "Detection",
        "Detections",
        "A way to notice a technique, or the data it needs.",
        "Something that stops it.",
        "A detection strategy of ATT&CK",
        "Process Creation, a data component",
        but="M1051 Update Software, a mitigation",
    ),
    _kind(
        "indicator",
        "Indicator",
        "Indicators",
        "A trace that points to an attack, such as an address or a file's hash.",
        "The malware it points to.",
        "An IPv4 address in advisory AA23-353A",
        "A file hash in the same advisory",
        but="BlackCat, malware",
    ),
    _kind(
        "report",
        "Report",
        "Reports",
        "A publication about threats, listing the things it covers.",
        "One of those things.",
        "AA23-353A #StopRansomware: ALPHV Blackcat",
        "APT1, the example report of OASIS",
        but="BlackCat, malware",
    ),
    _kind(
        "identity",
        "Party",
        "Parties",
        "A person, organisation or sector as a security file names it.",
        "An organisation of the corpus: the two meet only by a reviewed join.",
        "The authors named in the APT1 example",
        "A sector targeted in a report",
        but="APT29, a group",
    ),
    _kind(
        "location",
        "Location",
        "Locations",
        "A country or region as a security file names it.",
        "A place with a geometry.",
        "US-DC, in advisory AA23-353A",
        "A country in a report",
        but="A sector",
    ),
    _kind(
        "observation",
        "Observation",
        "Observations",
        "Something seen on a system or a network, or the fact that it was seen.",
        "A trace to look for, an indicator.",
        "An observed file in the sighting example of OASIS",
        "A sighting in the same file",
        but="A file hash in an advisory",
    ),
)


def _link(short: str, label: str, inverse: str, definition: str, is_not: str) -> LinkType:
    return LinkType(
        name=f"security.{short}",
        label=label,
        inverse_label=inverse,
        edge_class="descriptive",
        definition=definition,
        is_not=is_not,
        origins=_REFERENCE,
    )


_LINKS = (
    _link("uses", "uses", "used by", "The publisher says the first uses the second.", "Owns it."),
    _link(
        "mitigates", "mitigates", "mitigated by", "The first works against the second.", "Finds it."
    ),
    _link("detects", "detects", "detected by", "The first notices the second.", "Stops it."),
    _link("targets", "targets", "targeted by", "The first is aimed at the second.", "Uses it."),
    _link(
        "indicates",
        "indicates",
        "indicated by",
        "The first is a trace of the second.",
        "Proves it.",
    ),
    _link(
        "attributed_to", "attributed to", "behind", "The publisher names who did it.", "A proof."
    ),
    _link(
        "part_of",
        "is part of",
        "has part",
        "The first is a more exact form of the second.",
        "Uses it.",
    ),
    _link("serves", "serves", "served by", "The technique serves this goal.", "Is used by it."),
    _link("located_at", "located at", "location of", "The first is in the second.", "Targets it."),
    _link("covers", "covers", "covered in", "The report lists this thing.", "Says it is to blame."),
    _link("based_on", "based on", "basis of", "The first rests on the second.", "Is made by it."),
    _link(
        "related_to", "related to", "related to", "The publisher relates them, no more.", "A cause."
    ),
    _link(
        "went_through",
        "went through",
        "used in the attack",
        "The source says that the attack was carried by the second, or struck it.",
        "A weakness that nobody is said to have used.",
    ),
    LinkType(
        name="security.weakness_in",
        label="is in",
        inverse_label="has weakness",
        edge_class="structural",
        definition="The fault is in this product.",
        is_not="That a user of the product was attacked.",
        origins=_REFERENCE,
        from_kinds=frozenset({"security.weakness"}),
        to_kinds=frozenset({"product"}),
    ),
)


def thing_types() -> Sequence[ThingType]:
    """The kinds of things that the security datasets state."""
    return _THINGS


def link_types() -> Sequence[LinkType]:
    """The links that the security datasets state."""
    return _LINKS


# --- STIX 2.1 -------------------------------------------------------------------------------

#: STIX object types by kind. A type that is not here is counted as skipped, by its name.
STIX_KINDS: Mapping[str, str] = {
    "attack-pattern": "security.technique",
    "x-mitre-tactic": "security.tactic",
    "malware": "security.malware",
    "tool": "security.tool",
    "intrusion-set": "security.group",
    "threat-actor": "security.group",
    "campaign": "security.campaign",
    "course-of-action": "security.mitigation",
    "vulnerability": "security.weakness",
    "x-mitre-asset": "security.asset",
    "infrastructure": "security.asset",
    "x-mitre-detection-strategy": "security.detection",
    "x-mitre-analytic": "security.detection",
    "x-mitre-data-source": "security.detection",
    "x-mitre-data-component": "security.detection",
    "indicator": "security.indicator",
    "report": "security.report",
    "grouping": "security.report",
    "identity": "security.identity",
    "location": "security.location",
    "observed-data": "security.observation",
    "sighting": "security.observation",
    "file": "security.observation",
    "windows-registry-key": "security.observation",
    "ipv4-addr": "security.observation",
    "domain-name": "security.observation",
    "url": "security.observation",
}
#: STIX relationship types by link type; any other is stored as ``related_to`` with its own word.
STIX_LINKS: Mapping[str, str] = {
    "uses": "security.uses",
    "mitigates": "security.mitigates",
    "detects": "security.detects",
    "targets": "security.targets",
    "indicates": "security.indicates",
    "attributed-to": "security.attributed_to",
    "subtechnique-of": "security.part_of",
    "located-at": "security.located_at",
    "based-on": "security.based_on",
    "revoked-by": "replaced_by",
}
#: Reference fields inside an object, by the link they state from it.
STIX_REFS: Mapping[str, str] = {
    "object_refs": "security.covers",
    "sighting_of_ref": "security.based_on",
    "observed_data_refs": "security.based_on",
    "where_sighted_refs": "security.located_at",
    "x_mitre_analytic_refs": "security.based_on",
    "x_mitre_data_source_ref": "security.part_of",
}
_NUMBER_SOURCES = {
    "mitre-attack": "mitre-attack",
    "mitre-ics-attack": "mitre-attack",
    "mitre-mobile-attack": "mitre-attack",
    "mitre-atlas": "mitre-atlas",
    "cve": "cve",
}
_CVE = re.compile(r"\bCVE-\d{4}-\d{4,}\b")
#: A technique's number written inside a name, as CISA's files of 2026 do: ``... [T1486] (ENT)``.
_NUMBER_IN_NAME = re.compile(r"\[(T\d{4}(?:\.\d{3})?)\]")
_CITATION = re.compile(r"\(Citation: [^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
MAX_TEXT = 6_000


def _text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    plain = _MD_LINK.sub(r"\1", _CITATION.sub("", value)).replace("\x00", "")
    return plain.strip()[:MAX_TEXT]


def _time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str):
        return None
    try:
        found = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return found if found.tzinfo else found.replace(tzinfo=timezone.utc)


def _numbers(obj: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """``(scheme, value, url)`` of each public number the object goes by."""
    out: dict[tuple[str, str], str] = {}
    for ref in obj.get("external_references") or []:
        scheme = _NUMBER_SOURCES.get(str(ref.get("source_name") or "").lower())
        value = ref.get("external_id")
        if scheme and isinstance(value, str) and value:
            out.setdefault((scheme, value), str(ref.get("url") or ""))
    title = str(obj.get("name") or "")
    if obj["type"] == "attack-pattern":
        for value in _NUMBER_IN_NAME.findall(title):
            out.setdefault(("mitre-attack", value), "")
    if obj["type"] == "vulnerability":
        for value in _CVE.findall(title):
            out.setdefault(("cve", value), "")
    return [(scheme, value, url) for (scheme, value), url in out.items()]


def _label(obj: Mapping[str, Any]) -> str:
    named = _text(obj.get("name"))
    if named:
        return named[:300]
    for field in ("value", "key", "country", "region", "administrative_area"):
        if _text(obj.get(field)):
            return _text(obj[field])[:300]
    return f"{obj['type'].replace('-', ' ')} {obj['id'].partition('--')[2][:8]}"


def _thing(obj: Mapping[str, Any]) -> Thing:
    numbers = _numbers(obj)
    retired = bool(obj.get("revoked") or obj.get("x_mitre_deprecated"))
    props: dict[str, Any] = {"stix_type": obj["type"]}
    if _text(obj.get("description")):
        props["description"] = _text(obj["description"])
    aliases = [
        _text(a)
        for field in ("aliases", "x_mitre_aliases")
        for a in obj.get(field) or []
        if _text(a) and a != obj.get("name")
    ]
    if aliases:
        props["aliases"] = list(dict.fromkeys(aliases))[:50]
    if numbers:
        props["number"] = numbers[0][1]
        if numbers[0][2]:
            props["url"] = numbers[0][2]
    for field, key in (
        ("x_mitre_platforms", "platforms"),
        ("first_seen", "first_seen"),
        ("last_seen", "last_seen"),
        ("pattern", "pattern"),
        ("published", "published"),
    ):
        value = obj.get(field)
        if isinstance(value, list):
            props[key] = [_text(v) for v in value if _text(v)][:50]
        elif _text(value):
            props[key] = _text(value)
    return Thing(
        key=obj["id"],
        scheme="stix",
        kind=STIX_KINDS[obj["type"]],
        label=_label(obj),
        props=props,
        identifiers=() if retired else tuple((s, v) for s, v, _ in numbers),
        retired=retired,
    )


def _refs(obj: Mapping[str, Any], field: str) -> list[str]:
    value = obj.get(field)
    return [value] if isinstance(value, str) else [v for v in value or [] if isinstance(v, str)]


def read_stix(raw: bytes) -> Release:
    """The things and links of a STIX 2.1 bundle. A link one of whose ends the bundle does not hold
    is left out and counted, as is an object of a type this vocabulary has no kind for."""
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        raise UnreadableDataset(f"not JSON (is it STIX 1, in XML?): {exc}") from exc
    if not isinstance(doc, dict) or doc.get("type") != "bundle":
        raise UnreadableDataset("not a STIX bundle")
    objects = [o for o in doc.get("objects") or [] if isinstance(o, dict)]
    objects = [
        o for o in objects if isinstance(o.get("id"), str) and isinstance(o.get("type"), str)
    ]
    if not objects:
        raise UnreadableDataset("the bundle holds no object")
    skipped: Counter[str] = Counter()
    things: dict[str, Thing] = {}
    for obj in objects:
        if obj["type"] == "relationship":
            continue
        if obj["type"] not in STIX_KINDS:
            skipped[f"object {obj['type']}"] += 1
        else:
            things[obj["id"]] = _thing(obj)
    links: dict[str, Link] = {}

    relationships = {o["id"] for o in objects if o["type"] == "relationship"}

    def add(key: str, kind: str, a: str, b: str, props: Mapping[str, Any]) -> None:
        if b in relationships:
            skipped["mention of a link in a report's list (the link itself is kept)"] += 1
            return
        if a not in things or b not in things:
            skipped["link to an object the bundle does not hold as a thing"] += 1
        elif a == b:
            skipped["link from a thing to itself"] += 1
        else:
            links[key] = Link(key=key, type=kind, from_key=a, to_key=b, props=props)

    goals = {
        str(o.get("x_mitre_shortname")): o["id"] for o in objects if o["type"] == "x-mitre-tactic"
    }
    for obj in objects:
        if obj["type"] == "relationship":
            word = str(obj.get("relationship_type") or "")
            props: dict[str, Any] = {}
            if _text(obj.get("description")):
                props["description"] = _text(obj["description"])
            if obj.get("revoked") or obj.get("x_mitre_deprecated"):
                skipped["link its publisher retired"] += 1
                continue
            if word not in STIX_LINKS:
                props["word"] = word
            add(
                obj["id"],
                STIX_LINKS.get(word, "security.related_to"),
                str(obj.get("source_ref")),
                str(obj.get("target_ref")),
                props,
            )
            continue
        if obj["id"] not in things:
            continue
        for field, kind in STIX_REFS.items():
            for target in _refs(obj, field):
                add(f"{obj['id']}|{field}|{target}", kind, obj["id"], target, {})
        for phase in obj.get("kill_chain_phases") or []:
            goal = goals.get(str(phase.get("phase_name")))
            if goal:
                add(f"{obj['id']}|serves|{goal}", "security.serves", obj["id"], goal, {})
    collection = next((o for o in objects if o["type"] == "x-mitre-collection"), None)
    times = [t for t in (_time(o.get("modified")) for o in objects) if t]
    released = _time(collection.get("modified")) if collection else (max(times) if times else None)
    version = str((collection or {}).get("x_mitre_version") or "")
    if not version:
        version = released.date().isoformat() if released else str(doc.get("id") or "undated")
    return Release(version, released, tuple(things.values()), tuple(links.values()), skipped)


# --- CISA's list of exploited weaknesses ------------------------------------------------------


def read_kev(raw: bytes) -> Release:
    """CISA's catalogue of known exploited vulnerabilities: each weakness, its product, and the
    link between them. A product's key is the publisher's vendor and product words."""
    try:
        doc = json.loads(raw)
        rows = doc["vulnerabilities"]
        version = str(doc["catalogVersion"])
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not CISA's exploited list: {exc!r}") from exc
    things: dict[str, Thing] = {}
    links: dict[str, Link] = {}
    skipped: Counter[str] = Counter()
    for row in rows:
        cve = str(row.get("cveID") or "").strip()
        vendor = str(row.get("vendorProject") or "").strip()
        product = str(row.get("product") or "").strip()
        if not (_CVE.fullmatch(cve) and vendor and product):
            skipped["row with no number, vendor or product"] += 1
            continue
        key = f"{vendor}|{product}".lower()
        things.setdefault(
            key,
            Thing(
                key=key,
                scheme="cisa-kev",
                kind="product",
                label=product if vendor.lower() in product.lower() else f"{vendor} {product}",
                props={"vendor": vendor, "product": product},
            ),
        )
        props = {
            "description": _text(row.get("shortDescription")),
            "number": cve,
            "url": f"https://nvd.nist.gov/vuln/detail/{cve}",
            "listed_on": str(row.get("dateAdded") or ""),
            "used_by_ransomware": str(row.get("knownRansomwareCampaignUse") or ""),
            "action": _text(row.get("requiredAction")),
        }
        things[cve] = Thing(
            key=cve,
            scheme="cisa-kev",
            kind="security.weakness",
            label=str(row.get("vulnerabilityName") or cve).strip(),
            props={k: v for k, v in props.items() if v},
            identifiers=(("cve", cve),),
        )
        link = f"{cve}|in|{key}"
        links[link] = Link(key=link, type="security.weakness_in", from_key=cve, to_key=key)
    if not things:
        raise UnreadableDataset("the list holds no weakness")
    released = _time(doc.get("dateReleased"))
    return Release(version, released, tuple(things.values()), tuple(links.values()), skipped)


_ATTACK = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master"
_ATTACK_CREDIT = (
    "© The MITRE Corporation. This work is reproduced and distributed with the permission of "
    "The MITRE Corporation."
)
_CISA = "https://www.cisa.gov"
_OASIS = "https://raw.githubusercontent.com/oasis-open/cti-documentation/main/examples/example_json"


def _attack(dataset_id: str, title: str, path: str) -> DatasetSpec:
    return DatasetSpec(
        provider="mitre",
        dataset_id=dataset_id,
        title=title,
        url=f"{_ATTACK}/{path}",
        landing_url="https://attack.mitre.org/",
        licence="ATT&CK terms of use",
        licence_url="https://raw.githubusercontent.com/mitre/cti/master/LICENSE.txt",
        credit_text=_ATTACK_CREDIT,
        refresh=True,
    )


def _advisory(number: str, title: str, path: str) -> DatasetSpec:
    return DatasetSpec(
        provider="cisa",
        dataset_id=number.lower(),
        title=f"{number} {title}",
        url=f"{_CISA}/sites/default/files/{path}",
        landing_url=f"{_CISA}/news-events/cybersecurity-advisories/{number.lower()}",
        licence="TLP:CLEAR",
        licence_url="https://www.cisa.gov/tlp",
        credit_text="Source: Cybersecurity and Infrastructure Security Agency (CISA).",
        refresh=True,
    )


def _example(dataset_id: str, title: str, path: str) -> DatasetSpec:
    return DatasetSpec(
        provider="oasis",
        dataset_id=dataset_id,
        title=title,
        url=f"{_OASIS}/{path}",
        landing_url="https://oasis-open.github.io/cti-documentation/",
        licence="BSD-3-Clause",
        licence_url="https://github.com/oasis-open/cti-documentation/blob/main/LICENSE",
        credit_text="Example report of the OASIS Cyber Threat Intelligence committee.",
    )


#: CISA's own list of its advisories, the newest first.
CISA_FEED = f"{_CISA}/cybersecurity-advisories/cybersecurity-advisories.xml"
_ADVISORY = re.compile(r"<item>.*?</item>", re.DOTALL)
_NUMBER = re.compile(r"/cybersecurity-advisories/(aa\d{2}-\d{3}[a-z])<", re.IGNORECASE)
_TITLE = re.compile(r"<title>(.*?)</title>", re.DOTALL)
#: Only a file on CISA's own site: the page is text from outside, and what it names is fetched.
_STIX_FILE = re.compile(
    r'href="(?:https://www\.cisa\.gov)?/sites/default/files/'
    r'(\d{4}-\d{2}/[A-Za-z0-9._-]*stix[A-Za-z0-9._-]*\.json)"',
    re.IGNORECASE,
)


def cisa_advisories(fetch: Callable[[str], bytes]) -> dict[str, DatasetSpec]:
    """The advisories on CISA's list that come with a STIX file, by name. One that was corrected
    has two files on its page, and the later month is the one that holds."""
    out: dict[str, DatasetSpec] = {}
    items = _ADVISORY.findall(fetch(CISA_FEED).decode("utf-8", errors="replace"))
    if not items:
        raise UnreadableDataset(f"{CISA_FEED} lists no advisory: has its form changed?")
    for item in items:
        number, title = _NUMBER.search(item), _TITLE.search(item)
        if number is None:
            continue
        name = number.group(1).upper()
        page = fetch(f"{_CISA}/news-events/cybersecurity-advisories/{name.lower()}")
        files = sorted(set(_STIX_FILE.findall(page.decode("utf-8", errors="replace"))))
        if files:
            label = html.unescape(title.group(1)).strip() if title else ""
            out[f"cisa-{name.lower()}"] = _advisory(name, label, files[-1])
    return out


dataset_readers: Mapping[str, Reader] = {
    "stix": Reader(
        read_stix,
        {
            "attack-ics": _attack(
                "attack-ics", "MITRE ATT&CK for industrial systems", "ics-attack/ics-attack.json"
            ),
            "attack-enterprise": _attack(
                "attack-enterprise",
                "MITRE ATT&CK for enterprise",
                "enterprise-attack/enterprise-attack.json",
            ),
            "attack-mobile": _attack(
                "attack-mobile", "MITRE ATT&CK for mobile", "mobile-attack/mobile-attack.json"
            ),
            "capec": DatasetSpec(
                provider="mitre",
                dataset_id="capec",
                title="MITRE CAPEC, ways to attack software",
                url="https://raw.githubusercontent.com/mitre/cti/master/capec/2.1/stix-capec.json",
                landing_url="https://capec.mitre.org/",
                licence="CAPEC terms of use",
                licence_url="https://raw.githubusercontent.com/mitre/cti/master/LICENSE.txt",
                credit_text="CAPEC, The MITRE Corporation.",
                refresh=True,
            ),
            "atlas": DatasetSpec(
                provider="mitre",
                dataset_id="atlas",
                title="MITRE ATLAS, threats to AI systems",
                url="https://github.com/mitre-atlas/atlas-data/releases/latest/download/"
                "stix-atlas.json",
                landing_url="https://atlas.mitre.org/",
                licence="Apache-2.0",
                licence_url="https://github.com/mitre-atlas/atlas-data/blob/main/LICENSE",
                credit_text="MITRE ATLAS, The MITRE Corporation.",
                refresh=True,
            ),
            "cisa-aa23-353a": _advisory(
                "AA23-353A",
                "ALPHV Blackcat",
                "2024-02/AA23-353A-StopRansomware-ALPHV-Blackcat.stix_.json",
            ),
            "cisa-aa26-281a": _advisory(
                "AA26-281A", "advisory of October 2026", "2026-10/AA26-281A-stix.json"
            ),
            "cisa-aa26-293a": _advisory(
                "AA26-293A", "advisory of October 2026", "2026-10/AA26-293A-stix.json"
            ),
            "example-apt1": _example("example-apt1", "Example report: APT1", "apt1.json"),
            "example-poison-ivy": _example(
                "example-poison-ivy", "Example report: Poison Ivy", "poisonivy.json"
            ),
            "example-sighting": _example(
                "example-sighting", "Example: a sighting", "sighting-of-observed-data.json"
            ),
        },
        discover=cisa_advisories,
    ),
    "cisa-kev": Reader(
        read_kev,
        {
            "cisa-kev": DatasetSpec(
                provider="cisa",
                dataset_id="kev",
                title="CISA known exploited vulnerabilities",
                url=f"{_CISA}/sites/default/files/feeds/known_exploited_vulnerabilities.json",
                landing_url=f"{_CISA}/known-exploited-vulnerabilities-catalog",
                licence="CC0-1.0",
                licence_url="https://www.cisa.gov/sites/default/files/licenses/kev/license.txt",
                credit_text="Source: Cybersecurity and Infrastructure Security Agency (CISA).",
                refresh=True,
            )
        },
    ),
}
