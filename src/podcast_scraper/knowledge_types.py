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


class TypeRegistryError(ValueError):
    """A declaration that is incomplete, clashes with another or names something unknown."""


@dataclass(frozen=True)
class EntityType:
    """One kind of thing."""

    name: str
    label: str
    plural: str
    definition: str
    is_not: str
    same_when: str
    origins: frozenset[str]
    examples: Tuple[str, ...]
    counter_examples: Tuple[str, ...]
    #: It happens, and can hurt those who depend on what it strikes (RFC-151).
    event: bool = False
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
    def compared_as(self) -> str:
        """The kind the joining rules compare it as."""
        return self.family or self.name


#: What a link means to the platform's own readers, whatever its name (RFC-151):
#: ``depends`` the first needs the second; ``makes`` the first makes the second; ``kind_of`` the
#: first is a kind of the second; of an event, ``done_by`` who did it and ``done_with`` what it was
#: done with; ``counters`` the first works against the second.
ROLES = frozenset({"", "depends", "makes", "kind_of", "done_by", "done_with", "counters"})


@dataclass(frozen=True)
class RelationshipType:
    """One kind of link, read from ``from_kinds`` to ``to_kinds``; an empty set takes any kind."""

    name: str
    label: str
    inverse_label: str
    edge_class: str
    definition: str
    is_not: str
    origins: frozenset[str]
    from_kinds: frozenset[str] = frozenset()
    to_kinds: frozenset[str] = frozenset()
    #: It leads from an event to what the event strikes (RFC-151).
    strikes: bool = False
    role: str = ""
    #: The first is a part of the second: the two are never joined as one thing (RFC-152).
    part: bool = False


@dataclass(frozen=True)
class Registry:
    """Every declared kind and link type, by name."""

    entity_types: Mapping[str, EntityType]
    relationship_types: Mapping[str, RelationshipType]

    def accepts(self, link: str, from_kind: str, to_kind: str) -> bool:
        """Whether link type ``link`` may run between things of these kinds."""
        t = self.relationship_types[link]
        return (not t.from_kinds or from_kind in t.from_kinds) and (
            not t.to_kinds or to_kind in t.to_kinds
        )

    def playing(self, *roles: str) -> tuple[str, ...]:
        """The names of the link types that play one of ``roles``."""
        return tuple(sorted(n for n, t in self.relationship_types.items() if t.role in roles))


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
    role="depends",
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
    role="depends",
)

MAKES = RelationshipType(
    name="makes",
    label="makes",
    inverse_label="is made by",
    edge_class="structural",
    definition="The source names the first as the maker or supplier of the second.",
    is_not="Selling, using or owning what another makes.",
    origins=frozenset({REFERENCE}),
    role="makes",
)

KIND_OF = RelationshipType(
    name="kind_of",
    label="is a kind of",
    inverse_label="is the kind of",
    edge_class="structural",
    definition="The second names, in general, what the first is.",
    is_not="Being a part of it, or the same thing under another name.",
    origins=frozenset({REFERENCE}),
    role="kind_of",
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


def _check_link(t: RelationshipType, prefix: str | None, things: Mapping[str, EntityType]) -> None:
    _check_name(t.name, prefix)
    for field in ("label", "inverse_label", "definition", "is_not"):
        if not getattr(t, field).strip():
            raise TypeRegistryError(f"link type {t.name!r} has no {field}")
    if t.edge_class not in EDGE_CLASSES:
        raise TypeRegistryError(f"link type {t.name!r}: unknown edge class {t.edge_class!r}")
    if t.role not in ROLES:
        raise TypeRegistryError(f"link type {t.name!r}: unknown role {t.role!r}")
    if not t.origins or not t.origins <= ORIGINS:
        raise TypeRegistryError(f"link type {t.name!r} names no origin or an unknown one")
    unknown = sorted((t.from_kinds | t.to_kinds) - set(things))
    if unknown:
        raise TypeRegistryError(f"link type {t.name!r} names unknown kinds {unknown}")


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
    return Registry(things, links)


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
