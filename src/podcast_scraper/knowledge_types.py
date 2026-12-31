"""The registry of entity types and of relationship types between them.

An entity type is finer than ``entities.type``, which keeps its four values. The platform declares
its own here; an extension adds more with ``Extension.entity_types`` and
``Extension.relationship_types``, each name carrying the extension's prefix
(``security.technique``), so two modules cannot clash. The database
does not list the names: installed modules differ between deployments. Writers refuse a name nobody
declares.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Tuple

#: A registered name: the platform's own, or an extension's with its prefix. The CHECK on
#: ``entities.kind`` and ``links.type`` holds the same pattern.
NAME_PATTERN = r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)?$"
_NAME = re.compile(NAME_PATTERN)

EXTRACTED = "extracted"
REFERENCE = "reference"
INFERRED = "inferred"
ORIGINS = frozenset({EXTRACTED, REFERENCE, INFERRED})
EDGE_CLASSES = frozenset({"structural", "descriptive", "attribution", "discovery", "evidentiary"})


#: The core entity types, which every vertical's types extend (the ontology design): what
#: persists, what occurs or holds, and information about either. A role is no type: nothing is
#: stored as an asset, a supplier or a victim.
CORE_TYPES: Mapping[str, str] = {
    "agent": "A person, organisation or group that can act.",
    "offering": "A product or service that an agent provides to others.",
    "site": "A facility or piece of infrastructure at a place.",
    "material": "A substance or commodity.",
    "place": "A geographic area.",
    "event": "Something that happens, with a time.",
    "condition": "A standing state of something that can harm it or what depends on it.",
    "procedure": "A general way of doing something.",
    "information": "A document or a dataset.",
}
_ANY = frozenset(CORE_TYPES)
_HARMFUL = frozenset({"event", "condition"})
#: The core relationship types, each with the core types it runs from and to. ``None`` at both
#: ends: between two of one core type.
CORE_RELATIONSHIPS: Mapping[str, Optional[tuple[frozenset[str], frozenset[str]]]] = {
    "instance_of": None,
    "kind_of": None,
    "part_of": None,
    "located_in": (frozenset({"site", "agent", "event"}), frozenset({"place"})),
    "controls": (frozenset({"agent"}), frozenset({"agent"})),
    "provides": (frozenset({"agent"}), frozenset({"offering", "material"})),
    "operates": (frozenset({"agent"}), frozenset({"site"})),
    "depends_on": (
        frozenset({"agent", "offering", "site"}),
        frozenset({"agent", "offering", "site", "material", "place"}),
    ),
    "has_condition": (
        frozenset({"offering", "site", "material", "agent", "place"}),
        frozenset({"condition"}),
    ),
    "affects": (
        frozenset({"event"}),
        frozenset({"agent", "offering", "site", "material", "place"}),
    ),
    "causes": (frozenset({"event"}), _HARMFUL),
    "attributed_to": (frozenset({"event", "agent"}), frozenset({"agent"})),
    "uses": (
        frozenset({"event", "agent", "offering", "procedure"}),
        frozenset({"offering", "procedure"}),
    ),
    "counters": (
        frozenset({"procedure", "offering"}),
        frozenset({"condition", "procedure", "event", "offering"}),
    ),
    "about": (frozenset({"information"}), _ANY),
    "issued_by": (frozenset({"information"}), frozenset({"agent"})),
}


#: The version of the core above. A vertical's module states its own as ``version``.
CORE_VERSION = "1"


class TypeRegistryError(ValueError):
    """A declaration that is incomplete, clashes with another or names something unknown."""


@dataclass(frozen=True)
class EntityType:
    """One entity type of a vertical, or of the platform."""

    name: str
    label: str
    plural: str
    definition: str
    is_not: str
    same_when: str
    origins: frozenset[str]
    examples: Tuple[str, ...]
    counter_examples: Tuple[str, ...]
    #: The core type it extends (:data:`CORE_TYPES`).
    core: str = ""
    #: Its entities are kinds, not individuals: a product line, a technique, a commodity. An
    #: assertion about one needs what picks the individuals out, such as a version range.
    is_kind: bool = False
    #: A page about things, with the day it came out in ``published``: a search gives the things
    #: before it, and of two such pages the newer.
    document: bool = False
    #: A name that only holds its name is something else ("Taiwan Semiconductor", for Taiwan).
    whole_name: bool = False
    #: Kinds of one family are compared as one kind when datasets are joined (RFC-152): catalogues
    #: differ on which of them a thing is.
    family: str = ""
    #: Two datasets that each have one thing of a main name state one thing (RFC-152, rule 4).
    joins_by_name: bool = False
    #: Values of ``platforms`` that set a thing apart: one that runs on these only is not joined by
    #: name with one that runs on none of them.
    apart_where: frozenset[str] = frozenset()

    @property
    def harmful(self) -> bool:
        """It happens or holds, and can hurt what it bears on and whoever depends on that."""
        return self.core in _HARMFUL

    @property
    def compared_as(self) -> str:
        """The kind the joining rules compare it as."""
        return self.family or self.name


@dataclass(frozen=True)
class RelationshipType:
    """One relationship type, read from ``from_types`` to ``to_types``; an empty set takes any."""

    name: str
    label: str
    inverse_label: str
    edge_class: str
    definition: str
    is_not: str
    origins: frozenset[str]
    from_types: frozenset[str] = frozenset()
    to_types: frozenset[str] = frozenset()
    #: The core relationship type it extends (:data:`CORE_RELATIONSHIPS`); the core rules read it
    #: by this. Empty: only the vertical's own rules read it.
    core: str = ""
    #: It is declared the other way round than its core parent: "is a weakness in", for the core's
    #: "has the condition".
    inverse: bool = False

    @property
    def bears_on(self) -> bool:
        """It leads from what can harm to what it bears on: an event that affects, or a condition
        read from the condition to what has it."""
        return (self.core == "affects" and not self.inverse) or (
            self.core == "has_condition" and self.inverse
        )

    @property
    def keeps_apart(self) -> bool:
        """Its two ends are never one entity: a part and its whole, a kind and what it is a kind
        of (RFC-152)."""
        return self.core in ("part_of", "kind_of", "instance_of")


@dataclass(frozen=True)
class Registry:
    """Every declared kind and link type, by name."""

    entity_types: Mapping[str, EntityType]
    relationship_types: Mapping[str, RelationshipType]
    #: The core's version and each module's, as one text: stored with every release.
    version: str = ""

    def accepts(self, link: str, from_kind: str, to_kind: str) -> bool:
        """Whether a relationship of type ``link`` may run between entities of these types: by
        the ends the type declares, and, for a type with a core parent, by what the core allows.
        The core is asked here too because a type may declare no ends, and then says nothing of
        them: "kind of" holds between two kinds of one core type, "instance of" leads from an
        individual to a kind, and every other core relationship runs between its core types."""
        t = self.relationship_types[link]
        if (t.from_types and from_kind not in t.from_types) or (
            t.to_types and to_kind not in t.to_types
        ):
            return False
        a, b = self.entity_types.get(from_kind), self.entity_types.get(to_kind)
        if not t.core or a is None or b is None:
            return True
        first, second = (b, a) if t.inverse else (a, b)
        ends = CORE_RELATIONSHIPS[t.core]
        if ends is not None:
            return first.core in ends[0] and second.core in ends[1]
        if first.core != second.core:
            return False
        if t.core == "kind_of":
            return first.is_kind and second.is_kind
        if t.core == "instance_of":
            return not first.is_kind and second.is_kind
        return True

    def of_core(self, *cores: str) -> tuple[str, ...]:
        """The names of the relationship types that extend one of these core ones, declared in the
        core's own direction."""
        return tuple(
            sorted(
                n for n, t in self.relationship_types.items() if t.core in cores and not t.inverse
            )
        )


PRODUCT = EntityType(
    name="product",
    label="Product",
    plural="Products",
    definition="A good, a service or software that one party supplies and others buy or use.",
    is_not="The company that sells it, or the building that makes it.",
    same_when="A dataset's key or a reviewed join says so, never an equal name.",
    origins=frozenset({EXTRACTED, REFERENCE}),
    examples=(
        "Orion, by SolarWinds (CISA's list of exploited vulnerabilities, CVE-2020-10148)",
        "MOVEit Transfer, by Progress (the same list, CVE-2023-34362)",
    ),
    counter_examples=("SolarWinds, the company",),
    core="offering",
    is_kind=True,
)

COMPANY = EntityType(
    name="company",
    label="Company",
    plural="Companies",
    definition="A company as a dataset names it, such as the maker of a product.",
    is_not="The same as an organisation of the corpus: a reviewed join says that, never the name.",
    same_when="One dataset gives both the same key.",
    origins=frozenset({REFERENCE}),
    examples=(
        "Fresenius Kabi USA, LLC (FDA's list of shortages)",
        "Hikma Pharmaceuticals USA, Inc. (the same list)",
    ),
    counter_examples=("Orion, a product",),
    core="agent",
)

COUNTRY = EntityType(
    name="country",
    label="Country",
    plural="Countries",
    definition="A country or territory with a code of its own in ISO 3166.",
    is_not="Its government, or a region of it.",
    same_when="The three-letter code is the same.",
    origins=frozenset({REFERENCE}),
    examples=("Taiwan (TWN)", "Japan (JPN)"),
    counter_examples=("Taiwan Semiconductor, the company",),
    whole_name=True,
    core="place",
)

REPLACED_BY = RelationshipType(
    name="replaced_by",
    label="was replaced by",
    inverse_label="replaces",
    edge_class="structural",
    definition="The publisher of a dataset says that one of its things took the place of another.",
    is_not="A merge: both things stay.",
    origins=frozenset({REFERENCE}),
)

NEEDS = RelationshipType(
    name="needs",
    label="uses or needs",
    inverse_label="is used or needed by",
    edge_class="structural",
    definition="The source says that the first uses the second, relies on it, or would be "
    "harmed by trouble with it.",
    is_not="A plan, an advice, a mere possibility, a higher price alone, or the second needing the "
    "first.",
    origins=frozenset({EXTRACTED, REFERENCE}),
    core="depends_on",
)

CONNECTED_TO = RelationshipType(
    name="connected_to",
    label="is connected to",
    inverse_label="is connected to",
    edge_class="structural",
    definition="The source says that the two are joined, physically or technically, with no "
    "word on use.",
    is_not="Use, need, an agreement on paper, or being near.",
    origins=frozenset({EXTRACTED, REFERENCE}),
)

MAKES = RelationshipType(
    name="makes",
    label="makes",
    inverse_label="is made by",
    edge_class="structural",
    definition="The source names the first as the maker or supplier of the second.",
    is_not="Selling, using or owning what another makes.",
    origins=frozenset({REFERENCE}),
    from_types=frozenset({"company"}),
    to_types=frozenset({"product"}),
    core="provides",
)

KIND_OF = RelationshipType(
    name="kind_of",
    label="is a kind of",
    inverse_label="is the kind of",
    edge_class="structural",
    definition="The second names, in general, what the first is.",
    is_not="Being a part of it, or the same thing under another name.",
    origins=frozenset({REFERENCE}),
    core="kind_of",
)

BUILT_IN_THINGS: Tuple[EntityType, ...] = (PRODUCT, COMPANY, COUNTRY)
BUILT_IN_LINKS: Tuple[RelationshipType, ...] = (
    REPLACED_BY,
    NEEDS,
    CONNECTED_TO,
    MAKES,
    KIND_OF,
)


def _check_name(name: str, prefix: str | None) -> None:
    if not _NAME.fullmatch(name):
        raise TypeRegistryError(f"type name {name!r} does not match {NAME_PATTERN}")
    owner = name.partition(".")[0] if "." in name else None
    if owner != prefix:
        expected = f"start with {prefix + '.'!r}" if prefix else "have no prefix"
        raise TypeRegistryError(f"type name {name!r} must {expected}")


def _check_thing(t: EntityType, prefix: str | None) -> None:
    _check_name(t.name, prefix)
    for field in ("label", "plural", "definition", "is_not", "same_when"):
        if not getattr(t, field).strip():
            raise TypeRegistryError(f"kind {t.name!r} has no {field}")
    if len(t.examples) < 2 or not t.counter_examples:
        raise TypeRegistryError(f"kind {t.name!r} needs two examples and a counter-example")
    if not t.origins or not t.origins <= ORIGINS:
        raise TypeRegistryError(f"kind {t.name!r} names no origin or an unknown one")
    if t.core not in CORE_TYPES:
        raise TypeRegistryError(
            f"entity type {t.name!r} names no core type: one of {sorted(CORE_TYPES)}"
        )


def _check_link(t: RelationshipType, prefix: str | None, things: Mapping[str, EntityType]) -> None:
    _check_name(t.name, prefix)
    for field in ("label", "inverse_label", "definition", "is_not"):
        if not getattr(t, field).strip():
            raise TypeRegistryError(f"link type {t.name!r} has no {field}")
    if t.edge_class not in EDGE_CLASSES:
        raise TypeRegistryError(f"link type {t.name!r}: unknown edge class {t.edge_class!r}")
    if t.core and t.core not in CORE_RELATIONSHIPS:
        raise TypeRegistryError(f"relationship type {t.name!r}: unknown core {t.core!r}")
    if not t.origins or not t.origins <= ORIGINS:
        raise TypeRegistryError(f"link type {t.name!r} names no origin or an unknown one")
    unknown = sorted((t.from_types | t.to_types) - set(things))
    if unknown:
        raise TypeRegistryError(f"link type {t.name!r} names unknown kinds {unknown}")
    _check_ends(t, things)


def _check_ends(t: RelationshipType, things: Mapping[str, EntityType]) -> None:
    """The declared ends must be of core types that the core parent runs between."""
    if not t.core:
        return
    first, second = (t.to_types, t.from_types) if t.inverse else (t.from_types, t.to_types)
    ends = CORE_RELATIONSHIPS[t.core]
    a, b = ({things[n].core for n in side} for side in (first, second))
    if ends is None:
        if a and b and (len(a | b) > 1):
            raise TypeRegistryError(
                f"relationship type {t.name!r}: {t.core} holds between two of one core type, "
                f"not {sorted(a)} and {sorted(b)}"
            )
        return
    wrong = sorted((a - ends[0]) | (b - ends[1]))
    if wrong:
        raise TypeRegistryError(
            f"relationship type {t.name!r}: {t.core} does not run between these core types: "
            f"{wrong}"
        )


def build(extensions: Iterable[Any]) -> Registry:
    """The registry of the platform's types and those of ``extensions``; a bad declaration raises
    :class:`TypeRegistryError` naming it."""
    things: dict[str, EntityType] = {}
    links: dict[str, RelationshipType] = {}
    parts = [(None, BUILT_IN_THINGS, BUILT_IN_LINKS)]
    parts += [(e.name, tuple(e.entity_types()), tuple(e.relationship_types())) for e in extensions]
    for prefix, declared, _ in parts:
        for thing in declared:
            _check_thing(thing, prefix)
            if thing.name in things:
                raise TypeRegistryError(f"kind {thing.name!r} is declared twice")
            things[thing.name] = thing
    for prefix, _, declared_links in parts:
        for link in declared_links:
            _check_link(link, prefix, things)
            if link.name in links:
                raise TypeRegistryError(f"link type {link.name!r} is declared twice")
            links[link.name] = link
    versions = [f"core/{CORE_VERSION}"]
    versions += sorted(f"{e.name}/{getattr(e, 'version', '0')}" for e in extensions)
    return Registry(things, links, " ".join(versions))


#: The vocabularies this package ships beside its own types: modules with ``name``,
#: ``entity_types()``, ``relationship_types()`` and ``dataset_readers``, as an extension has.
VOCABULARIES: Tuple[str, ...] = (
    "podcast_scraper.security_knowledge",
    "podcast_scraper.event_knowledge",
    "podcast_scraper.report_knowledge",
)


def modules() -> list[Any]:
    """Whatever declares types: the shipped vocabularies, then the installed extensions."""
    from podcast_scraper.extensions import load_extensions

    return [importlib.import_module(name) for name in VOCABULARIES] + list(load_extensions())


_built: Optional[tuple[list[Any], Registry]] = None


@dataclass(frozen=True)
class CompetencyQuestion:
    """A question a vertical must answer from what its sources state (the ontology design,
    "Documenting the ontology"). A closed one names the test that proves its answer on a fixture;
    an open one says what is missing, so that a gap is written down and not found by a user."""

    number: int
    question: str
    closed: bool
    #: The test function that proves the answer, in the vertical's competency test module.
    test: str = ""
    #: What is missing for an answer, for one that is not closed.
    gap: str = ""


def competency_questions() -> dict[str, tuple[CompetencyQuestion, ...]]:
    """The questions each module of the process declares (``competency_questions``), by its
    name. A module that declares none is not there."""
    found = {m.name: tuple(getattr(m, "competency_questions", ())) for m in modules()}
    return {name: questions for name, questions in found.items() if questions}


def registry() -> Registry:
    """The registry of this process: built once for the modules there are, and again when those
    change, as when a test installs an extension."""
    global _built
    found = modules()
    # The modules themselves are held, not their addresses: a freed one's address is used again.
    held = _built[0] if _built is not None else None
    if held is None or len(held) != len(found) or any(a is not b for a, b in zip(held, found)):
        _built = (found, build(found))
    assert _built is not None
    return _built[1]
