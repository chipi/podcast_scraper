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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import quote

from podcast_scraper import cpe_names, purl_names
from podcast_scraper.extensions import Extension
from podcast_scraper.knowledge_data import (
    DatasetSpec,
    Entity,
    gunzip,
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

name = "security"
#: The version of this module's types. Stored with every release.
version = "1"

_REFERENCE = frozenset({REFERENCE})


#: Catalogues differ on whether a program is malware or a tool, and one name is one program; but
#: not one for phones and one for none: LokiBot is two.
_SOFTWARE: Mapping[str, Any] = {
    "family": "software",
    "joins_by_name": True,
    "apart_where": frozenset({"android", "ios"}),
}


#: Each entity type's core type, and whether its entities are kinds: what a catalogue lists is
#: mostly a kind of thing (a technique, a family of malware), not one occurrence of it.
_CORE: Mapping[str, tuple[str, bool]] = {
    "technique": ("procedure", True),
    "tactic": ("procedure", True),
    "malware": ("offering", True),
    "tool": ("offering", True),
    "group": ("agent", False),
    "campaign": ("event", False),
    "mitigation": ("procedure", True),
    # A standing fault of a product. That it is exploited is a dated property, not its type.
    "weakness": ("condition", False),
    "asset": ("offering", True),
    "detection": ("procedure", True),
    "indicator": ("information", False),
    "report": ("information", False),
    "identity": ("agent", False),
    "location": ("place", False),
    "observation": ("information", False),
}


def _kind(
    short: str,
    label: str,
    plural: str,
    definition: str,
    is_not: str,
    *examples: str,
    but: str,
    **says: Any,
) -> EntityType:
    return EntityType(
        name=f"security.{short}",
        label=label,
        plural=plural,
        definition=definition,
        is_not=is_not,
        same_when="One dataset gives both the same permanent key, or two give the same number.",
        origins=_REFERENCE,
        examples=examples,
        counter_examples=(but,),
        core=_CORE[short][0],
        is_kind=_CORE[short][1],
        **says,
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
        **_SOFTWARE,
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
        **_SOFTWARE,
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
        joins_by_name=True,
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
        document=True,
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


def _of(*shorts: str) -> frozenset[str]:
    return frozenset(s if s == "product" else f"security.{s}" for s in shorts)


#: The entity types each relationship type runs between, as STIX 2.1 allows them and the catalogues
#: use them. One that is missing here takes any: a report covers anything, and "related to" says
#: no more than that.
_ENDS: Mapping[str, tuple[frozenset[str], frozenset[str]]] = {
    "uses": (
        _of("campaign", "group", "identity", "malware", "tool", "technique"),
        _of("technique", "malware", "tool", "asset"),
    ),
    "mitigates": (_of("mitigation"), _of("technique", "malware", "tool", "weakness")),
    "detects": (_of("detection"), _of("technique")),
    "targets": (
        _of("campaign", "group", "malware", "tool", "technique"),
        _of("identity", "location", "weakness", "asset"),
    ),
    "indicates": (
        _of("indicator"),
        _of("technique", "campaign", "group", "malware", "tool", "asset"),
    ),
    "attributed_to": (_of("campaign", "group"), _of("group", "identity")),
    "serves": (_of("technique"), _of("tactic")),
    "part_of": (_of("detection"), _of("detection")),
    "covers": (_of("report", "observation"), frozenset()),
    "located_at": (frozenset(), _of("location", "identity")),
    "based_on": (
        _of("detection", "observation", "indicator"),
        _of("detection", "observation", "malware"),
    ),
    "went_through": (_of("campaign"), _of("product")),
}


def _link(
    short: str, label: str, inverse: str, definition: str, is_not: str, **says: Any
) -> RelationshipType:
    from_types, to_types = _ENDS.get(short, (frozenset(), frozenset()))
    says = {"from_types": from_types, "to_types": to_types, **says}
    return RelationshipType(
        name=f"security.{short}",
        label=label,
        inverse_label=inverse,
        edge_class="descriptive",
        definition=definition,
        is_not=is_not,
        origins=_REFERENCE,
        **says,
    )


_LINKS = (
    _link(
        "uses",
        "uses",
        "is used by",
        "The publisher says the first uses the second.",
        "Owns it.",
        core="uses",
    ),
    _link(
        "mitigates",
        "protects against",
        "is countered by",
        "The first works against the second.",
        "Finds it.",
        core="counters",
    ),
    _link("detects", "detects", "is detected by", "The first notices the second.", "Stops it."),
    _link("targets", "targets", "is targeted by", "The first is aimed at the second.", "Uses it."),
    _link(
        "indicates",
        "is a sign of",
        "is recognised by",
        "The first is a trace of the second.",
        "Proves it.",
    ),
    _link(
        "attributed_to",
        "is attributed to",
        "is said to be behind",
        "The publisher names who did it.",
        "A proof.",
        core="attributed_to",
    ),
    _link(
        "part_of",
        "is part of",
        "has the part",
        "The first is a component of the second, as a data component of its data source.",
        "A more exact form of it: a sub-technique is a kind of its technique.",
        core="part_of",
    ),
    _link(
        "serves",
        "is a way to",
        "is done through",
        "The technique serves this goal.",
        "Is used by it.",
    ),
    _link(
        "located_at",
        "is located in",
        "is the location of",
        "The first is in the second.",
        "Targets it.",
    ),
    _link(
        "covers",
        "reports on",
        "is reported in",
        "The report lists this thing.",
        "Says it is to blame.",
        core="about",
    ),
    _link(
        "based_on",
        "is based on",
        "is the basis of",
        "The first rests on the second.",
        "Is made by it.",
    ),
    _link(
        "related_to",
        "is related to",
        "is related to",
        "The publisher relates them, no more.",
        "A cause.",
    ),
    _link(
        "went_through",
        "went through",
        "was used in the attack",
        "The source says that the attack was carried by the second, or struck it.",
        "A weakness that nobody is said to have used.",
        core="affects",
    ),
    RelationshipType(
        name="security.weakness_in",
        label="is a weakness in",
        inverse_label="has the weakness",
        edge_class="structural",
        definition="The fault is in this product.",
        is_not="That a user of the product was attacked.",
        origins=_REFERENCE,
        from_types=frozenset({"security.weakness"}),
        to_types=frozenset({"product"}),
        core="has_condition",
        inverse=True,
    ),
)


#: What the vertical must answer on an empty platform from public catalogues, with no model.
#: tests/unit/podcast_scraper/db/test_competency_security.py proves each closed one on a fixture.
competency_questions = (
    CompetencyQuestion(
        1,
        "What does this exploited vulnerability bear on?",
        True,
        test="test_1_what_an_exploited_vulnerability_bears_on",
    ),
    CompetencyQuestion(
        2,
        "Who is said to be behind this campaign, and what did it use?",
        True,
        test="test_2_who_is_behind_a_campaign_and_what_it_used",
    ),
    CompetencyQuestion(
        3,
        "What counters its techniques, and how many of them?",
        True,
        test="test_3_what_counters_its_techniques",
    ),
    CompetencyQuestion(
        4,
        "Where is it documented, in catalogues and in content?",
        True,
        test="test_4_where_it_is_documented",
    ),
    CompetencyQuestion(
        5,
        "What did this campaign go through?",
        False,
        gap="Public catalogues say it in prose only: no source we load states it as a "
        "relationship.",
    ),
    CompetencyQuestion(
        6,
        "Who depends on what was affected?",
        False,
        gap="No public catalogue states who depends on what. It comes from an installation's own "
        "records, or from a report whose reading is attested.",
    ),
)


def entity_types() -> Sequence[EntityType]:
    """The kinds of things that the security datasets state."""
    return _THINGS


def relationship_types() -> Sequence[RelationshipType]:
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
    # A sub-technique is a more exact technique, not a component of one.
    "subtechnique-of": "kind_of",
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


#: A value in a STIX pattern: ``ipv4-addr:value = '198.51.100.7'``.
_PATTERN_VALUE = re.compile(r"=\s*'((?:[^'\\]|\\.)+)'")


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


def _traces(obj: Mapping[str, Any]) -> list[str]:
    """The values an indicator's pattern looks for: addresses, domains, hashes."""
    if obj["type"] != "indicator":
        return []
    return list(dict.fromkeys(_PATTERN_VALUE.findall(str(obj.get("pattern") or ""))))


def _label(obj: Mapping[str, Any]) -> str:
    named = _text(obj.get("name")) or next(iter(_traces(obj)), "")
    if named:
        return named[:300]
    for field in ("value", "key", "country", "region", "administrative_area"):
        if _text(obj.get(field)):
            return _text(obj[field])[:300]
    return f"{obj['type'].replace('-', ' ')} {obj['id'].partition('--')[2][:8]}"


def _thing(obj: Mapping[str, Any]) -> Entity:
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
    # Whoever looks up any one of its values finds it.
    aliases += [v for v in _traces(obj) if v != _label(obj)]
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
        ("valid_from", "valid_from"),
        ("valid_until", "valid_until"),
        ("published", "published"),
    ):
        value = obj.get(field)
        if isinstance(value, list):
            props[key] = [_text(v) for v in value if _text(v)][:50]
        elif _text(value):
            props[key] = _text(value)
    return Entity(
        key=obj["id"],
        scheme="stix",
        entity_type=STIX_KINDS[obj["type"]],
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
    things: dict[str, Entity] = {}
    rows_read = Rows(skipped)
    for obj in objects:
        with rows_read.one():
            if obj["type"] == "relationship":
                continue
            if obj["type"] not in STIX_KINDS:
                skipped[f"object {obj['type']}"] += 1
            else:
                things[obj["id"]] = _thing(obj)
    rows_read.check()
    links: dict[str, Relationship] = {}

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
            links[key] = Relationship(key=key, type=kind, from_key=a, to_key=b, props=props)

    goals = {
        str(o.get("x_mitre_shortname")): o["id"] for o in objects if o["type"] == "x-mitre-tactic"
    }
    rows_read = Rows(skipped)
    for obj in objects:
        with rows_read.one():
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
    rows_read.check()
    collection = next((o for o in objects if o["type"] == "x-mitre-collection"), None)
    times = [t for t in (_time(o.get("modified")) for o in objects) if t]
    released = _time(collection.get("modified")) if collection else (max(times) if times else None)
    version = str((collection or {}).get("x_mitre_version") or "")
    if not version:
        version = released.date().isoformat() if released else str(doc.get("id") or "undated")
    return Release(version, released, tuple(things.values()), tuple(links.values()), skipped)


# --- CISA's list of exploited weaknesses ------------------------------------------------------


#: What the NVD calls the three parts of a product identifier.
_CPE_PARTS = {"a": "application", "o": "operating system", "h": "hardware"}
#: The most version ranges kept for one product of one vulnerability; the rest is counted.
MAX_RANGES = 400
#: The most bytes one statement's ranges may take. The store refuses a larger statement whole,
#: and a statement that is not there reads as "nothing known": so it is cut here, and says so.
MAX_STATED_BYTES = 12_000
#: The most names kept of what a product is affected only together with.
MAX_ONLY_WITH = 12
_TOO_MANY_NAMES = f"names a product is stated together with, beyond {MAX_ONLY_WITH}"


def gather_nvd(ask: Callable[..., bytes], spec: DatasetSpec) -> bytes:
    """Every page of the NVD's answer as one document: it gives 2,000 records at a time."""
    try:
        doc = json.loads(ask(spec.url))
        rows = list(doc["vulnerabilities"])
        while len(rows) < int(doc["totalResults"]):
            more = json.loads(ask(f"{spec.url}&startIndex={len(rows)}"))["vulnerabilities"]
            if not more:
                break
            rows += more
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not the NVD's answer: {exc!r}") from exc
    return json.dumps({**doc, "vulnerabilities": rows}).encode()


def _cpe_words(vendor: str, product: str) -> str:
    """A name from the words of a product identifier, which carries no title."""

    def words(text: str) -> str:
        return " ".join(w.capitalize() for w in text.replace("\\", "").replace("_", " ").split())

    name, maker = words(product), words(vendor)
    return name if maker.lower() in name.lower() else f"{maker} {name}"


def _nvd_range(match: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    """One affected range as the record states it: bounds, each included or excluded; one exact
    version; every version ("*"); or no version at all ("-"). With it, what the record states it
    for: the update, and the edition, language or platform."""
    names = {
        "versionStartIncluding": "from",
        "versionStartExcluding": "from_excluding",
        "versionEndIncluding": "to",
        "versionEndExcluding": "to_excluding",
    }
    said: dict[str, Any] = {
        ours: str(match[theirs]).replace("\\", "")
        for theirs, ours in names.items()
        if match.get(theirs)
    }
    version, update = fields[cpe_names.VERSION], fields[cpe_names.UPDATE]
    if not said:
        if version == "*":
            said = {"any": True}
        elif version in cpe_names.NO_VALUE:
            said = {"unstated": True}
        else:
            said = {"exact": version.replace("\\", "")}
    if update not in cpe_names.NO_VALUE:
        # Whatever it is stated with: "every version, service pack 2" is not every version.
        said["update"] = cpe_names.words(update)
    only_for = [fields[i] for i in cpe_names.QUALIFIERS if fields[i] not in cpe_names.NO_VALUE]
    if only_for:
        said["only_for"] = ", ".join(cpe_names.words(f) for f in only_for)
    return said


def _beside(
    nodes: Sequence[Sequence[Mapping[str, Any]]], at: int, skipped: Counter[str]
) -> list[str]:
    """The products that the node ``at`` of an "AND" configuration is stated together with:
    those of its other nodes, vulnerable themselves or not. A record that names firmware on
    certain hardware, or one program on a system where both are at fault, says of each side
    that it holds together with the other."""
    others = [
        cpe_names.fields(m["criteria"]) for n, node in enumerate(nodes) if n != at for m in node
    ]
    names = sorted({_cpe_words(f[cpe_names.VENDOR], f[cpe_names.PRODUCT]) for f in others})
    more = len(names) - MAX_ONLY_WITH
    if more > 0:
        # Said, so that whoever runs one that is left out does not read the list as whole.
        skipped[_TOO_MANY_NAMES] += more
        names = names[:MAX_ONLY_WITH] + [f"and {more} more"]
    return names


def _fitted(
    ranges: list[dict[str, Any]], names: list[list[str]], skipped: Counter[str], cut: bool
) -> dict[str, Any]:
    """What a statement says, small enough to be stored: its ranges, and once each the names
    that ranges are stated together with. Cut from the end until it fits, and marked so (as it
    is when ``cut`` says ranges were left out before). The store refuses a larger statement
    whole, and a statement that is not there reads as "nothing known"."""
    while True:
        used = sorted({r["with"] for r in ranges if "with" in r})
        said: dict[str, Any] = {
            "versions": [{**r, "with": used.index(r["with"])} if "with" in r else r for r in ranges]
        }
        if used:
            said["only_with"] = [names[i] for i in used]
        if cut:
            said["truncated"] = True
        if not ranges or len(json.dumps(said)) <= MAX_STATED_BYTES:
            return said
        kept = len(ranges) * 3 // 4
        skipped["version ranges cut to fit one statement"] += len(ranges) - kept
        ranges, cut = ranges[:kept], True


def read_nvd(raw: bytes) -> Release:
    """The NVD's records of the vulnerabilities CISA lists as exploited: each vulnerability, the
    products it is in by their identifier (CPE vendor and product), and the versions the record
    states as affected. A range whose end is excluded names the first fixed version.

    What a record says beside the bounds stays with the range it says it of: every version
    ("*") or no version at all ("-"), which are not the same; the update of an exact version;
    the edition or platform; and what the product is named only together with (the record's
    "AND": a package on certain systems, firmware on certain hardware; ``with`` on a range is
    the place of those names in the statement's ``only_with``). Nothing of one range is spread
    over the others."""
    try:
        doc = json.loads(raw)
        rows = doc["vulnerabilities"]
        stamp = str(doc["timestamp"])
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not the NVD's answer: {exc!r}") from exc
    things: dict[str, Entity] = {}
    stated: dict[str, dict[str, Any]] = {}
    skipped: Counter[str] = Counter()
    rows_read = Rows(skipped)
    for row in rows:
        with rows_read.one():
            record = row["cve"]
            cve = str(record["id"]).strip()
            if not _CVE.fullmatch(cve):
                skipped["record with no CVE number"] += 1
                continue
            texts = [d["value"] for d in record.get("descriptions") or [] if d.get("lang") == "en"]
            props = {
                "description": _text(texts[0]) if texts else "",
                "number": cve,
                "url": f"https://nvd.nist.gov/vuln/detail/{cve}",
                "listed_on": str(record.get("cisaExploitAdd") or ""),
                "action": _text(record.get("cisaRequiredAction")),
            }
            things[cve] = Entity(
                key=cve,
                scheme="cve",
                entity_type="security.weakness",
                label=str(record.get("cisaVulnerabilityName") or cve).strip(),
                props={k: v for k, v in props.items() if v},
                identifiers=(("cve", cve),),
            )
            matches = []
            for conf in record.get("configurations") or []:
                nodes = [node.get("cpeMatch") or [] for node in conf.get("nodes") or []]
                together = str(conf.get("operator") or "").upper() == "AND"
                for at, held in enumerate(nodes):
                    vulnerable = [m for m in held if m.get("vulnerable")]
                    beside = _beside(nodes, at, skipped) if together and vulnerable else []
                    matches += [(m, beside) for m in vulnerable]
            if not matches:
                skipped["record that names no product"] += 1
            for match, beside in matches:
                fields = cpe_names.fields(match["criteria"])
                part, vendor, product = fields[2:5]
                key = f"{part}:{vendor}:{product}"
                if key not in things:
                    things[key] = Entity(
                        key=key,
                        scheme="cpe",
                        entity_type="product",
                        label=_cpe_words(vendor, product),
                        props={
                            "vendor": vendor,
                            "product": product,
                            "part": _CPE_PARTS.get(part, part),
                        },
                        identifiers=(("cpe", f"cpe:2.3:{part}:{vendor}:{product}"),),
                    )
                found = stated.setdefault(
                    f"{cve}|in|{key}",
                    {"cve": cve, "product": key, "versions": [], "with": []},
                )
                one = _nvd_range(match, fields)
                if beside:
                    # Kept once for the statement: many ranges are named with the same others.
                    if beside not in found["with"]:
                        found["with"].append(beside)
                    one["with"] = found["with"].index(beside)
                if one not in found["versions"]:
                    found["versions"].append(one)
    rows_read.check()
    if not things:
        raise UnreadableDataset("the answer holds no vulnerability")
    links = []
    for key, found in stated.items():
        ranges = found["versions"]
        if len(ranges) > MAX_RANGES:
            skipped[f"version ranges beyond {MAX_RANGES} for one product"] += (
                len(ranges) - MAX_RANGES
            )
            ranges = ranges[:MAX_RANGES]
        # Whoever holds a version against a cut statement must not read "outside" from it.
        said = _fitted(ranges, found["with"], skipped, cut=len(ranges) < len(found["versions"]))
        links.append(
            Relationship(
                key=key,
                type="security.weakness_in",
                from_key=found["cve"],
                to_key=found["product"],
                props=said,
            )
        )
    return Release(stamp[:10], _time(stamp), tuple(things.values()), tuple(links), skipped)


#: The package ecosystems whose vulnerability records are read. npm's file is the large one
#: (some 215 MB in 2026): nearly all of it is notices of malicious packages, which are no
#: vulnerabilities and are passed over unread.
OSV_ECOSYSTEMS = ("Maven", "PyPI", "Go", "NuGet", "RubyGems", "crates.io", "Packagist", "npm")
#: Records that are notices of a malicious package, by the name of their file.
_OSV_NOT_READ = ("MAL-",)
#: CISA's list, for the numbers of the vulnerabilities that are known to be exploited.
_KEV_LIST = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
#: The most versions kept of those a record lists one by one as affected.
MAX_LISTED = 2000
#: What a record of a package is kept with: enough to read it, and nothing that moves by itself.
_OSV_KEPT = ("id", "aliases", "upstream", "modified", "summary", "affected")


def gather_osv(fetch: Callable[..., bytes], spec: DatasetSpec) -> bytes:
    """The records of the package ecosystems that are about a vulnerability CISA lists as
    exploited, as one document: each ecosystem's whole file is fetched and only those records
    are kept. Nothing about anybody's packages is asked of anyone."""
    import io
    import zipfile

    try:
        listed = json.loads(fetch(_KEV_LIST))["vulnerabilities"]
        exploited = {str(row["cveID"]).strip() for row in listed}
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not CISA's list of exploited vulnerabilities: {exc!r}") from exc
    kept: dict[str, dict[str, Any]] = {}
    for ecosystem in OSV_ECOSYSTEMS:
        try:
            with zipfile.ZipFile(io.BytesIO(fetch(f"{spec.url}/{ecosystem}/all.zip"))) as files:
                for name in files.namelist():
                    if name.startswith(_OSV_NOT_READ):
                        continue
                    record = json.loads(files.read(name))
                    said = {
                        record.get("id"),
                        *record.get("aliases", ()),
                        *record.get("upstream", ()),
                    }
                    if exploited & said and not record.get("withdrawn"):
                        kept[str(record["id"])] = {k: record[k] for k in _OSV_KEPT if k in record}
        except (ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            raise UnreadableDataset(f"not the records of {ecosystem}: {exc!r}") from exc
    if not kept:
        raise UnreadableDataset("no record of a package is about an exploited vulnerability")
    found = {
        "exploited": sorted(
            exploited
            & {
                i
                for r in kept.values()
                for i in (r["id"], *r.get("aliases", ()), *r.get("upstream", ()))
            }
        ),
        "records": [kept[key] for key in sorted(kept)],
    }
    return json.dumps(found, sort_keys=True).encode()


def _osv_ranges(affected: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The ranges an entry states by the versions of its ecosystem, each from the version that
    brought the fault in to the one that fixed it (excluded) or the last one affected (included).
    Ranges by commits of a repository say nothing of a released version, and are left out."""
    out: list[dict[str, Any]] = []
    for stated in affected.get("ranges") or ():
        if stated.get("type") not in ("ECOSYSTEM", "SEMVER"):
            continue
        start: Optional[str] = None
        ends = {"fixed": "to_excluding", "limit": "to_excluding", "last_affected": "to"}
        for event in stated.get("events") or ():
            if "introduced" in event:
                # Brought in again before any end: where it began is the first of them.
                start = str(event["introduced"]) if start is None else start
                continue
            for theirs, ours in ends.items():
                if theirs not in event:
                    continue
                if start is None:
                    # An end with no beginning: where it began is not stated, and not made up.
                    out.append({"unstated": True})
                else:
                    out.append(
                        {**({} if start == "0" else {"from": start}), ours: str(event[theirs])}
                    )
                start = None
        if start is not None:
            # Brought in, and no end stated: every version from there on.
            out.append({"any": True} if start == "0" else {"from": start})
    return out


def read_osv(raw: bytes) -> Release:
    """Records of package ecosystems (OSV) about exploited vulnerabilities: each vulnerability by
    its CVE number, the packages it is in by their package identifier (PURL), and the versions
    stated as affected, both as ranges and as the versions a record lists one by one."""
    try:
        doc = json.loads(raw)
        exploited, records = set(doc["exploited"]), list(doc["records"])
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not records of packages: {exc!r}") from exc
    things: dict[str, Entity] = {}
    stated: dict[str, dict[str, Any]] = {}
    skipped: Counter[str] = Counter()
    latest = ""
    rows_read = Rows(skipped)
    for record in records:
        with rows_read.one():
            said = {record["id"], *record.get("aliases", ()), *record.get("upstream", ())}
            numbers = sorted(n for n in exploited & said if _CVE.fullmatch(n))
            if not numbers:
                skipped["record of no exploited vulnerability"] += 1
                continue
            latest = max(latest, str(record.get("modified") or "")[:10])
            for cve in numbers:
                things.setdefault(
                    cve,
                    Entity(
                        key=cve,
                        scheme="cve",
                        entity_type="security.weakness",
                        label=_text(record.get("summary")) or cve,
                        props={"number": cve, "url": f"https://osv.dev/vulnerability/{cve}"},
                        identifiers=(("cve", cve),),
                    ),
                )
            for affected in record.get("affected") or ():
                package = affected.get("package") or {}
                if str(package.get("ecosystem") or "").partition(":")[0] not in OSV_ECOSYSTEMS:
                    # A record may name packages of several ecosystems. One that is not read
                    # whole here would look watched for the few packages such records name.
                    skipped["entry of an ecosystem that is not read"] += 1
                    continue
                purl = purl_names.package(str(package.get("purl") or ""))
                if not purl or not package.get("name"):
                    skipped["entry with no package identifier"] += 1
                    continue
                key = purl.removeprefix("pkg:")
                if key not in things:
                    name, ecosystem = str(package["name"]), str(package.get("ecosystem") or "")
                    things[key] = Entity(
                        key=key,
                        scheme="purl",
                        entity_type="product",
                        label=f"{name} ({ecosystem})" if ecosystem else name,
                        props={"ecosystem": ecosystem, "name": name, "part": "package"},
                        identifiers=(("purl", purl),),
                    )
                ranges = _osv_ranges(affected)
                listed = [str(v) for v in affected.get("versions") or ()]
                if not ranges and not listed:
                    # The entry names the package and no version: that is what it states.
                    ranges = [{"unstated": True}]
                for cve in numbers:
                    found = stated.setdefault(
                        f"{cve}|in|{key}",
                        {"cve": cve, "package": key, "versions": [], "listed": {}},
                    )
                    found["versions"] += [r for r in ranges if r not in found["versions"]]
                    found["listed"].update(dict.fromkeys(listed))
    rows_read.check()
    if not stated:
        raise UnreadableDataset("the records name no package")
    links = []
    for key, found in stated.items():
        ranges = found["versions"]
        if len(ranges) > MAX_RANGES:
            skipped[f"version ranges beyond {MAX_RANGES} for one product"] += (
                len(ranges) - MAX_RANGES
            )
            ranges = ranges[:MAX_RANGES]
        said_of = _fitted(ranges, [], skipped, cut=len(ranges) < len(found["versions"]))
        listed = list(found["listed"])
        if listed:
            # A version the record lists is affected, whatever the order of versions is. Fewer
            # of them only means that fewer are known exactly: the ranges still stand.
            kept = listed[:MAX_LISTED]
            while kept and len(json.dumps({**said_of, "listed": kept})) > MAX_STATED_BYTES:
                kept = kept[: len(kept) * 3 // 4]
            said_of["listed"] = kept
            if len(kept) < len(listed):
                said_of["listed_cut"] = True
                skipped["versions listed one by one, beyond what one statement holds"] += len(
                    listed
                ) - len(kept)
        links.append(
            Relationship(
                key=key,
                type="security.weakness_in",
                from_key=found["cve"],
                to_key=found["package"],
                props=said_of,
            )
        )
    when = _time(latest) if latest else None
    return Release(latest or "none", when, tuple(things.values()), tuple(links), skipped)


def read_kev(raw: bytes) -> Release:
    """CISA's catalogue of known exploited vulnerabilities: each weakness, its product, and the
    link between them. A product's key is the publisher's vendor and product words."""
    try:
        doc = json.loads(raw)
        rows = doc["vulnerabilities"]
        version = str(doc["catalogVersion"])
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not CISA's exploited list: {exc!r}") from exc
    things: dict[str, Entity] = {}
    links: dict[str, Relationship] = {}
    skipped: Counter[str] = Counter()
    rows_read = Rows(skipped)
    for row in rows:
        with rows_read.one():
            cve = str(row.get("cveID") or "").strip()
            vendor = str(row.get("vendorProject") or "").strip()
            product = str(row.get("product") or "").strip()
            if not (_CVE.fullmatch(cve) and vendor and product):
                skipped["row with no number, vendor or product"] += 1
                continue
            key = f"{vendor}|{product}".lower()
            things.setdefault(
                key,
                Entity(
                    key=key,
                    scheme="cisa-kev",
                    entity_type="product",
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
            # A vulnerability is the one its CVE number names, whichever list states it.
            things[cve] = Entity(
                key=cve,
                scheme="cve",
                entity_type="security.weakness",
                label=str(row.get("vulnerabilityName") or cve).strip(),
                props={k: v for k, v in props.items() if v},
                identifiers=(("cve", cve),),
            )
            link = f"{cve}|in|{key}"
            links[link] = Relationship(
                key=link, type="security.weakness_in", from_key=cve, to_key=key
            )
    rows_read.check()
    if not things:
        raise UnreadableDataset("the list holds no weakness")
    released = _time(doc.get("dateReleased"))
    return Release(version, released, tuple(things.values()), tuple(links.values()), skipped)


_CISA = "https://www.cisa.gov"
_OASIS = "https://raw.githubusercontent.com/oasis-open/cti-documentation/main/examples/example_json"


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
        authority="curator",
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
        authority="curator",
    )


_ADVISORY = re.compile(r"<item>.*?</item>", re.DOTALL)
_NUMBER = re.compile(r"/cybersecurity-advisories/(aa\d{2}-\d{3}[a-z])<", re.IGNORECASE)
_TITLE = re.compile(r"<title>(.*?)</title>", re.DOTALL)
#: Only a file on CISA's own site: the page is text from outside, and what it names is fetched.
_STIX_FILE = re.compile(
    r'href="(?:https://www\.cisa\.gov)?/sites/default/files/'
    r'(\d{4}-\d{2}/[A-Za-z0-9._-]*stix[A-Za-z0-9._-]*\.json)"',
    re.IGNORECASE,
)


def cisa_advisories(fetch: Callable[..., bytes], spec: DatasetSpec) -> dict[str, DatasetSpec]:
    """The advisories on CISA's list that come with a STIX file, by name. One that was corrected
    has two files on its page, and the later month is the one that holds."""
    out: dict[str, DatasetSpec] = {}
    items = _ADVISORY.findall(fetch(spec.url).decode("utf-8", errors="replace"))
    if not items:
        raise UnreadableDataset(f"{spec.url} lists no advisory: has its form changed?")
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


def read_misp_actors(raw: bytes) -> Release:
    """The threat actors of the MISP galaxy, with the other names each goes by. One that its editors
    call similar to a group of ATT&CK is related to it: they do not say that the two are one."""
    try:
        doc = json.loads(raw)
        rows, version = doc["values"], str(doc["version"])
        things, links = [], []
        skipped: Counter[str] = Counter()
        rows_read = Rows(skipped)
        for row in rows:
            with rows_read.one():
                key, label, meta = str(row["uuid"]), _text(row["value"]), row.get("meta") or {}
                if not label:
                    skipped["actor without a name"] += 1
                    continue
                refs = [r for r in meta.get("refs") or () if str(r).startswith("http")]
                props = {
                    "description": _text(row.get("description")),
                    "aliases": sorted({_text(n) for n in meta.get("synonyms") or ()} - {"", label})[
                        :40
                    ],
                    "url": refs[0] if refs else "",
                    "said_to_be_from": _text(meta.get("country")),
                    "targets": [_text(v) for v in (meta.get("cfr-suspected-victims") or ())][:30],
                }
                kept = {k: v for k, v in props.items() if v}
                # Its number in ATT&CK stands among its other names, and is what joins the two.
                numbers = tuple(
                    ("mitre-attack", n)
                    for n in kept.get("aliases", ())
                    if re.fullmatch(r"G\d{4}", n)
                )
                things.append(Entity(key, "misp", "security.group", label, kept, numbers))
                for other in {
                    r["dest-uuid"] for r in row.get("related") or () if r["type"] == "similar"
                }:
                    links.append(
                        Relationship(
                            key=f"{key}|like|{other}",
                            type="security.related_to",
                            from_key=key,
                            to_key=f"id:object:stix:intrusion-set--{other}",
                        )
                    )
        rows_read.check()
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise UnreadableDataset(f"not the galaxy's list of threat actors: {exc!r}") from exc
    if not things:
        raise UnreadableDataset("the list holds no actor")
    return Release(version, None, tuple(things), tuple(links), skipped)


#: CISA's industrial advisories are thousands of small files; the newest are read, and the source
#: keeps those that were read before.
_ICS_NEWEST = 150
_ICS_FILE = re.compile(r"csaf_files/OT/white/\d{4}/(icsm?a)-(\d{2}-\d{3}-\d{2})\.json")
_ICS_RAW = "https://raw.githubusercontent.com/cisagov/CSAF/develop/"
_EPSS = "https://epss.empiricalsecurity.com/epss_scores-current.csv.gz"
#: Some 10 MB unpacked in 2026.
_EPSS_BYTES = 128 * 1024 * 1024


def gather_ics(fetch: Callable[..., bytes], spec: DatasetSpec) -> bytes:
    """The newest advisories in one document, each weakness with FIRST's estimate of how likely it
    is to be attacked, in three steps: the number itself moves every day and says no more."""
    try:
        tree = json.loads(fetch(spec.url))
        found = [(m[2], x["path"]) for x in tree["tree"] if (m := _ICS_FILE.fullmatch(x["path"]))]
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not CISA's list of advisories: {exc!r}") from exc
    if tree.get("truncated") or not found:
        raise UnreadableDataset("CISA's list of advisories is not whole")
    paths = [path for _number, path in sorted(found)[-_ICS_NEWEST:]]
    with ThreadPoolExecutor(8) as pool:
        advisories = [json.loads(raw) for raw in pool.map(lambda p: fetch(_ICS_RAW + p), paths)]
    wanted = {v.get("cve") for a in advisories for v in a.get("vulnerabilities") or ()}
    likely = {}
    for line in gunzip(fetch(_EPSS), _EPSS_BYTES).decode("utf-8").splitlines():
        cve, _, rest = line.partition(",")
        if cve in wanted:
            likely[cve] = _likely(float(rest.partition(",")[0]))
    return json.dumps({"advisories": advisories, "likely": likely}, sort_keys=True).encode()


def _likely(chance: float) -> str:
    """The chance of an attack within 30 days, in words that do not change every day."""
    return "high" if chance >= 0.5 else "raised" if chance >= 0.1 else "low"


def read_ics(raw: bytes) -> Release:
    """Weaknesses in industrial and medical equipment, each in the products its advisory names."""
    things: dict[str, Entity] = {}
    links: dict[str, Relationship] = {}
    skipped: Counter[str] = Counter()
    latest = ""
    try:
        doc = json.loads(raw)
        rows_read = Rows(skipped)
        for advisory in doc["advisories"]:
            with rows_read.one():
                about = advisory["document"]
                number, day = (
                    about["tracking"]["id"],
                    about["tracking"]["initial_release_date"][:10],
                )
                latest = max(latest, about["tracking"]["current_release_date"][:10])
                title = _text(about["title"])
                products = _ics_products(advisory["product_tree"].get("branches") or ())
                url = f"{_CISA}/news-events/ics-advisories/{number.lower()}"
                for fault in advisory.get("vulnerabilities") or ():
                    cve = str(fault.get("cve") or "")
                    hit = {
                        products[p]
                        for p in (fault.get("product_status") or {}).get("known_affected") or ()
                        if p in products
                    }
                    if not _CVE.fullmatch(cve) or not hit:
                        skipped["weakness with no number or product"] += 1
                        continue
                    kind = _text((fault.get("cwe") or {}).get("name"))
                    fixes = [_text(f.get("details")) for f in fault.get("remediations") or ()]
                    said = [_text(n["text"]) for n in fault.get("notes") or () if n.get("text")]
                    props = {
                        "description": said[0] if said else "",
                        "number": cve,
                        "url": url,
                        "listed_on": day,
                        "advisory": f"{number} {title}",
                        "action": fixes[0] if fixes else "",
                        "likely_to_be_attacked": doc["likely"].get(cve, ""),
                    }
                    label = f"{title}: {kind or 'weakness'} ({cve})"
                    held = {k: v for k, v in props.items() if v}
                    things.setdefault(
                        cve, Entity(cve, "cve", "security.weakness", label, held, (("cve", cve),))
                    )
                    for vendor, product in sorted(hit):
                        key = f"{vendor}|{product}".lower()
                        name = (
                            product if vendor.lower() in product.lower() else f"{vendor} {product}"
                        )
                        names = {"vendor": vendor, "product": product}
                        things.setdefault(key, Entity(key, "cisa-ics", "product", name, names))
                        link = f"{cve}|in|{key}"
                        links[link] = Relationship(link, "security.weakness_in", cve, key)
        rows_read.check()
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise UnreadableDataset(f"not CISA's industrial advisories: {exc!r}") from exc
    if not things:
        raise UnreadableDataset("the advisories hold no weakness")
    return Release(latest, _time(latest), tuple(things.values()), tuple(links.values()), skipped)


def _ics_products(branches: Any, vendor: str = "", product: str = "") -> dict[str, tuple[str, str]]:
    """``product id -> (vendor, product)``: the tree goes from the vendor over the product to its
    versions."""
    out: dict[str, tuple[str, str]] = {}
    for branch in branches:
        kind, name = branch.get("category"), _text(branch.get("name"))
        v = name if kind == "vendor" else vendor
        p = name if kind == "product_name" else product
        if "product" in branch and v and p:
            out[branch["product"]["product_id"]] = (v, p)
        out |= _ics_products(branch.get("branches") or (), v, p)
    return out


_FLOW_RAW = "https://raw.githubusercontent.com/center-for-threat-informed-defense/attack-flow/main/"


def gather_flows(fetch: Callable[..., bytes], spec: DatasetSpec) -> bytes:
    """The corpus of attack flows in one document, by file name. Where nothing stands on the canvas
    is left out."""
    try:
        paths = [x["path"] for x in json.loads(fetch(spec.url))["tree"]]
    except (ValueError, KeyError, TypeError) as exc:
        raise UnreadableDataset(f"not the list of attack flows: {exc!r}") from exc
    paths = sorted(p for p in paths if p.startswith("corpus/") and p.endswith(".afb"))
    with ThreadPoolExecutor(8) as pool:
        raws = list(pool.map(lambda p: fetch(_FLOW_RAW + quote(p)), paths))
    flows = {p: json.loads(raw).get("objects") for p, raw in zip(paths, raws)}
    return json.dumps(flows, sort_keys=True).encode()


def _fields(item: Mapping[str, Any]) -> dict[str, Any]:
    return {p[0]: p[1] for p in item.get("properties") or () if isinstance(p, list) and len(p) == 2}


def _technique(fields: Mapping[str, Any]) -> str:
    """The technique's number, which the editor writes by itself or within a pair."""
    found = re.search(r"\bT\d{4}(?:\.\d{3})?\b", json.dumps(fields.get("ttp") or fields))
    return found[0] if found else ""


def read_flows(raw: bytes) -> Release:
    """Attacks that analysts took apart step by step, each with the techniques of ATT&CK it used."""
    things: list[Entity] = []
    links: dict[str, Relationship] = {}
    skipped: Counter[str] = Counter()
    latest = ""
    try:
        rows_read = Rows(skipped)
        for path, objects in json.loads(raw).items():
            with rows_read.one():
                flow = next((o for o in objects or () if o.get("id") == "flow"), None)
                about = _fields(flow) if flow else {}
                label = _text(about.get("name")) or path.rpartition("/")[2].removesuffix(".afb")
                steps = [_fields(o) for o in objects or () if o.get("id") == "action"]
                if flow is None or not steps or about.get("scope") == "attack-tree":
                    skipped["file that is not the flow of an attack"] += 1
                    continue
                # The editor writes a date as a text, and since its third version as an object.
                day = re.search(r"\d{4}-\d{2}-\d{2}", json.dumps(about.get("created")))
                made = day[0] if day else ""
                latest = max(latest, made)
                sources = [
                    _fields({"properties": r[1]}) for r in about.get("external_references") or ()
                ]
                key = path.rpartition("/")[2].removesuffix(".afb").casefold()
                props = {
                    "description": _text(about.get("description")),
                    "url": next((str(r["url"]) for r in sources if r.get("url")), ""),
                    "steps": [_text(s.get("name")) for s in steps if s.get("name")][:60],
                }
                kept = {k: v for k, v in props.items() if v}
                things.append(
                    Entity(key, "attack-flow", "security.campaign", f"{label} (flow)", kept)
                )
                for number in {_technique(s) for s in steps} - {""}:
                    link = f"{key}|uses|{number}"
                    links[link] = Relationship(
                        link, "security.uses", key, f"number:mitre-attack:{number}"
                    )
        rows_read.check()
    except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise UnreadableDataset(f"not the corpus of attack flows: {exc!r}") from exc
    if not things:
        raise UnreadableDataset("the corpus holds no flow")
    return Release(latest or "undated", None, tuple(things), tuple(links.values()), skipped)


#: How many answers of a TAXII collection are asked for at once, and how many pages at most.
_TAXII_PAGE, _TAXII_PAGES = 1000, 200


def gather_taxii(fetch: Callable[..., bytes], spec: DatasetSpec) -> bytes:
    """All objects of a TAXII 2.1 collection as one STIX bundle. The address is the collection's:
    ``https://host/api-root/collections/<id>/``. Of an object that came in several versions, the
    latest is kept."""
    base = spec.url.rstrip("/").removesuffix("/objects") + "/objects/"
    latest: dict[str, Any] = {}
    after = ""
    for _ in range(_TAXII_PAGES):
        address = f"{base}?limit={_TAXII_PAGE}" + (
            f"&next={quote(after, safe='')}" if after else ""
        )
        raw = fetch(address, {"Accept": "application/taxii+json;version=2.1"})
        try:
            page = json.loads(raw)
            objects = page.get("objects") or []
            for item in objects:
                held = latest.get(item["id"])
                if held is None or _version_of(held) <= _version_of(item):
                    latest[item["id"]] = item
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise UnreadableDataset(f"{spec.url} is not a TAXII 2.1 collection: {exc!r}") from exc
        after = str(page.get("next") or "")
        if not page.get("more") or not after:
            bundle = {"type": "bundle", "objects": [latest[i] for i in sorted(latest)]}
            return json.dumps(bundle, sort_keys=True).encode()
    raise UnreadableDataset(f"{spec.url} holds more than {_TAXII_PAGE * _TAXII_PAGES} objects")


def _version_of(item: Mapping[str, Any]) -> str:
    return str(item.get("modified") or item.get("created") or "")


dataset_readers: Mapping[str, Reader] = {
    "stix": Reader(
        read_stix,
        {
            "example-apt1": _example("example-apt1", "Example report: APT1", "apt1.json"),
            "example-poison-ivy": _example(
                "example-poison-ivy", "Example report: Poison Ivy", "poisonivy.json"
            ),
            "example-sighting": _example(
                "example-sighting", "Example: a sighting", "sighting-of-observed-data.json"
            ),
        },
    ),
    "taxii": Reader(read_stix, gather=gather_taxii),
    "cisa-kev": Reader(read_kev),
    "nvd": Reader(read_nvd, gather=gather_nvd),
    "osv": Reader(read_osv, gather=gather_osv),
    "cisa-advisories": Reader(read_stix, discover=cisa_advisories),
    "cisa-ics": Reader(read_ics, gather=gather_ics),
    "misp-actors": Reader(read_misp_actors),
    "attack-flow": Reader(read_flows, gather=gather_flows),
}


EXTENSION = Extension(
    name=name,
    entity_types=entity_types,
    relationship_types=relationship_types,
    dataset_readers=dataset_readers,
    vocabulary_version=version,
    competency_questions=competency_questions,
)
