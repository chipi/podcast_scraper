"""The shapes of the ontology, and the registry that is built from it.

The ontology itself is data: modules of entity types and relationship types, kept in the database
and seeded from the files of :mod:`podcast_scraper.ontology`. Nothing is declared here. This
module holds what a declaration looks like, the checks it must pass, and the registry the platform
asks: every type by name, with the core it extends and what follows from that.

An entity type is finer than ``entities.type``, which keeps its four values. A vertical's names
carry its prefix (``security.technique``), so two modules cannot clash; the platform's own carry
none. Writers refuse a name the ontology does not hold.
"""

from __future__ import annotations

import base64
import hashlib
import re
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence, Tuple

#: A registered name: the platform's own, or an extension's with its prefix. The CHECK on
#: ``entities.kind`` and ``links.type`` holds the same pattern.
NAME_PATTERN = r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)?$"
_NAME = re.compile(NAME_PATTERN)
_WORD = re.compile(r"[a-z][a-z0-9_]*")

EXTRACTED = "extracted"
REFERENCE = "reference"
INFERRED = "inferred"
ORIGINS = frozenset({EXTRACTED, REFERENCE, INFERRED})
EDGE_CLASSES = frozenset({"structural", "descriptive", "attribution", "discovery", "evidentiary"})


@dataclass(frozen=True)
class CoreType:
    """One of the few types every entity type extends: what persists, what occurs or holds, and
    information about either. A role is no type: nothing is stored as an asset, a supplier or a
    victim."""

    name: str
    definition: str
    #: Its entities can harm what they bear on: an event, a condition.
    harmful: bool = False


@dataclass(frozen=True)
class CoreRelationship:
    """One of the few relationship types a vertical's own may extend, with the core types it runs
    from and to."""

    name: str
    from_types: frozenset[str] = frozenset()
    to_types: frozenset[str] = frozenset()
    #: It holds between two entities of one core type, whichever: "part of", "kind of".
    same_core_type: bool = False
    #: The end that is what harms, where one is: an event that affects (``from``), a condition that
    #: something has (``to``). The rules read a relationship from that end.
    harm_at: str = ""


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
    #: The core type it extends (a core type of the module ``core``).
    core: str = ""
    #: Its entities are kinds, not individuals: a product line, a technique, a commodity. An
    #: assertion about one needs what picks the individuals out, such as a version range.
    is_kind: bool = False
    #: A page about things, with the day it came out in ``published``: a search gives the things
    #: before it, and of two such pages the newer.
    document: bool = False
    #: A name that only holds its name is something else ("Taiwan Semiconductor", for Taiwan).
    whole_name: bool = False
    #: Kinds of one family are compared as one kind when datasets are joined: catalogues
    #: differ on which of them a thing is.
    family: str = ""
    #: Two datasets that each have one thing of a main name state one thing (the name rule).
    joins_by_name: bool = False
    #: Values of ``platforms`` that set a thing apart: one that runs on these only is not joined by
    #: name with one that runs on none of them.
    apart_where: frozenset[str] = frozenset()
    #: What makes two entries of different datasets one entity, for a reader of what each says:
    #: the rule a checker is given when a pair is proposed and no number settles it. Empty: its
    #: pairs are never put to a checker. Kinds of one family say the same.
    same_by_reading: str = ""

    #: Why it is modelled so, where that is not plain from the definition.
    note: str = ""
    #: Worked out when the registry is built, from its core type: its entities happen or hold
    #: and can hurt what they bear on and whoever depends on that. Not part of a declaration.
    harmful: bool = False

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
    #: The core relationship type it extends (one of the module ``core``); the core rules read it
    #: by this. Empty: only the vertical's own rules read it.
    core: str = ""
    #: It is declared the other way round than its core parent: "is a weakness in", for the core's
    #: "has the condition".
    inverse: bool = False

    #: Why it is modelled so, where that is not plain from the definition.
    note: str = ""
    #: Worked out when the registry is built, from its core parent: it leads from what can harm
    #: to what it bears on (an event that affects, or a condition read from the condition to what
    #: has it). Not part of a declaration.
    bears_on: bool = False

    @property
    def keeps_apart(self) -> bool:
        """Its two ends are never one entity: a part and its whole, a kind and what it is a kind
        of."""
        return self.core in ("part_of", "kind_of", "instance_of")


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


#: The kinds of value a property holds: what a surface needs to know to show it.
PROPERTY_KINDS = (
    "text",
    "day",
    "number",
    "yes_no",
    "list",
    "link",
    "links",
    # Four that hold more than a value, each shown in a way of its own: a point on the map, the
    # words a statement rests on, ranges of versions, and groups of names.
    "point",
    "proof",
    "ranges",
    "groups",
)

#: What the platform reads a property as, beside showing it.
PROPERTY_ROLES = ("", "event_day")

_DAY = re.compile(r"\d{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01])([T ]\d{2}:\d{2}\S*)?)?)?")


def _scalar(value: Any) -> bool:
    return not isinstance(value, (dict, list))


def _web(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def _count(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == value
        and abs(value) != float("inf")
    )


def fits(kind: str, value: Any) -> bool:
    """Whether ``value`` is of the kind a property declares. A day is a year, a month or a day,
    as a source gives it, with or without a time after it. Nothing, an empty text and an empty
    list fit every kind: the source says nothing."""
    if value is None or value == "" or value == []:
        return True
    if kind == "text":
        return isinstance(value, str)
    if kind == "day":
        return isinstance(value, str) and _DAY.fullmatch(value) is not None
    if kind == "number":
        return _count(value)
    if kind == "yes_no":
        return isinstance(value, bool)
    if kind == "list":
        return isinstance(value, list) and all(_scalar(v) for v in value)
    if kind == "link":
        return _web(value)
    if kind == "links":
        return isinstance(value, list) and all(_web(v) for v in value)
    if kind == "point":
        return isinstance(value, list) and len(value) == 2 and all(_count(v) for v in value)
    if kind in ("proof", "ranges"):
        return isinstance(value, list) and all(isinstance(v, dict) for v in value)
    if kind == "groups":
        return isinstance(value, list) and all(
            isinstance(v, list) and all(_scalar(x) for x in v) for v in value
        )
    return False


@dataclass(frozen=True)
class Property:
    """A property of an entity type or of a relationship type: what a source may say of one,
    beside its name and its relationships. A module declares the properties of its own types, so
    that a surface shows them without a list of its own. The core declares those that any type
    may carry and the platform itself reads (``type`` empty), each with what it is used for."""

    name: str
    label: str
    #: The entity type or relationship type it is a property of; ``<module>.*`` for every type
    #: of one module; empty for any type (the core).
    type: str = ""
    kind: str = "text"
    definition: str = ""
    #: For a property of the core: what the platform does with it.
    used_for: str = ""
    #: What the platform reads it as, beside showing it. ``event_day``: a day an event is dated
    #: by, told in the property's own words ("listed on").
    role: str = ""


#: The shapes a surface can draw an entity in, and the forms an icon comes in: complete in
#: itself; bare lines, drawn in white on the type's colour; or a drawing with holes, laid on a disc.
LOOK_SHAPES = ("ellipse", "round-rectangle", "round-hexagon", "round-octagon")
ICON_FORMS = ("", "whole", "lines", "on_disc")
#: The kinds of file an icon may be, by the end of its name, and the most one may weigh.
ICON_MEDIA = {".png": "image/png", ".svg": "image/svg+xml"}
ICON_BYTES = 256 * 1024
#: The largest a type is drawn on a graph.
LOOK_SIZES = range(1, 201)
_COLOUR = re.compile(r"#[0-9a-fA-F]{6}")
#: A look by the beginning of an id is for the entities of one catalogue's own namespace.
_ID_PREFIX = re.compile(r"object:[a-z0-9_-]+:[\x21-\x7e]*")


@dataclass(frozen=True)
class Look:
    """How the entities of a type are drawn: a colour, a shape, a size and an icon. A module
    declares the look of its own types, with the icon as a file beside its ontology file, so
    that a surface draws them without a table of its own.

    With ``id_prefix`` it is the look of the entities whose id begins so, whatever their type:
    a source has its own types, finer than ours, and its publisher has an icon for each."""

    #: The entity type; ``<module>.*`` for a look by ``id_prefix``.
    type: str
    id_prefix: str = ""
    colour: str = ""
    border: str = ""
    shape: str = ""
    #: Its height on a graph: what a story starts from is large, a detail of it small.
    size: int = 0
    #: The icon's file, beside the module's file. Its content is read into ``icon_data``.
    icon: str = ""
    icon_form: str = ""
    #: For ``on_disc``: the middle of the drawing, in the drawing's own units.
    icon_disc: str = ""
    icon_media: str = ""
    #: The file itself, in base64: what the database holds and a surface is given.
    icon_data: str = ""
    #: The SHA-256 of the file, which a surface asks for it by: another picture, another name.
    icon_sha: str = ""
    #: Whose picture it is and under which licence, for a surface to say where it shows it.
    icon_credit: str = ""


@dataclass(frozen=True)
class SourceKind:
    """A kind of source that content comes from: a podcast, a news outlet, a publisher of
    analyses. A module that brings a content type brings the kind of its sources with it."""

    name: str
    label: str
    definition: str


@dataclass(frozen=True)
class KnownPair:
    """Two entities of different datasets that a module knows to be one (``same``) or two
    (``apart``), by their ids: what reading the catalogues settled once, so that no rule and no
    checker has to find it again. The joining rules read it: ``apart`` as a person's decision is
    read, ``same`` as evidence that the rules' limits still hold."""

    a: str
    b: str
    kind: str
    why: str


KNOWN_PAIR_KINDS = ("same", "apart")

#: The rules some code works out, each with the levels that code knows by name and the steps it
#: follows. A module declares a rule's words, the order of its levels (the most direct first) and
#: the core relationship each follows; it cannot declare a rule, a level or a number of steps
#: that no code works out.
WORKED_OUT: Mapping[str, Tuple[Tuple[str, ...], int]] = {
    "exposure": (("dependent", "provider", "kind"), 1),
}


@dataclass(frozen=True)
class RuleLevel:
    """One level of a rule: how directly what it derives follows, and the core relationship the
    rule follows to reach it."""

    name: str
    core: str
    definition: str = ""


@dataclass(frozen=True)
class Rule:
    """A rule of inference, declared: what it derives, in which words, and by which steps. The
    code that works it out reads these; it does not name a relationship of its own."""

    name: str
    definition: str
    #: The words a derived statement is said in: never stronger than the rule allows.
    says: str = ""
    #: How many steps of dependence it follows at most.
    steps: int = 1
    #: Its levels, the most direct first.
    levels: Tuple[RuleLevel, ...] = ()

    def core_of(self, level: str) -> str:
        """The core relationship the rule follows for this level."""
        for each in self.levels:
            if each.name == level:
                return each.core
        raise TypeRegistryError(f"rule {self.name!r} has no level {level!r}")


@dataclass(frozen=True)
class Module:
    """One module of the ontology, as it is written: the core, the platform's own types, or the
    vocabulary of one vertical. It is data: read from a file, kept in the database
    (:mod:`podcast_scraper.ontology`)."""

    name: str
    version: str
    title: str = ""
    about: str = ""
    core_types: Tuple[CoreType, ...] = ()
    core_relationships: Tuple[CoreRelationship, ...] = ()
    entity_types: Tuple[EntityType, ...] = ()
    relationship_types: Tuple[RelationshipType, ...] = ()
    questions: Tuple[CompetencyQuestion, ...] = ()
    rules: Tuple[Rule, ...] = ()
    source_kinds: Tuple[SourceKind, ...] = ()
    properties: Tuple[Property, ...] = ()
    looks: Tuple[Look, ...] = ()
    known_pairs: Tuple[KnownPair, ...] = ()
    #: Of the text it was read from, so that the same text is not loaded twice.
    sha256: str = field(default="", compare=False)


#: The module of the core, and the one whose types carry no prefix: no vertical owns them.
CORE, PLATFORM = "core", "platform"


@dataclass(frozen=True)
class Registry:
    """Every declared entity type and relationship type, by name, with the core they extend."""

    entity_types: Mapping[str, EntityType]
    relationship_types: Mapping[str, RelationshipType]
    #: The core's version and each module's, as one text: stored with every release.
    version: str = ""
    core_types: Mapping[str, CoreType] = field(default_factory=dict)
    core_relationships: Mapping[str, CoreRelationship] = field(default_factory=dict)
    #: The questions each module must answer, by its name.
    questions: Mapping[str, Tuple[CompetencyQuestion, ...]] = field(default_factory=dict)
    #: The modules it was built from, by name, with their version.
    modules: Mapping[str, str] = field(default_factory=dict)
    #: The rules of inference the modules declare, by name.
    rules: Mapping[str, Rule] = field(default_factory=dict)
    #: The kinds of source the modules declare, by name.
    source_kinds: Mapping[str, SourceKind] = field(default_factory=dict)
    #: The properties the modules declare, by the type they are of; the core's under "".
    properties: Mapping[str, Tuple[Property, ...]] = field(default_factory=dict)
    #: The look of each entity type that declares one, and the looks by the beginning of an id,
    #: the longest beginning first.
    looks: Mapping[str, Look] = field(default_factory=dict)
    looks_by_id: Tuple[Look, ...] = ()
    #: The pairs the modules know to be one entity or two, each with the smaller id first.
    known_pairs: Tuple[KnownPair, ...] = ()

    def same_by_reading(self, type_name: str) -> str:
        """What makes two entries of ``type_name`` one entity for a reader: its own rule, or the
        one its family states. Empty when none is declared."""
        one = self.entity_types.get(type_name)
        if one is None:
            return ""
        if one.same_by_reading:
            return one.same_by_reading
        stated = sorted(
            t.same_by_reading
            for t in self.entity_types.values()
            if t.same_by_reading and t.compared_as == one.compared_as
        )
        return stated[0] if stated else ""

    def properties_of(self, type_name: str) -> Tuple[Property, ...]:
        """The properties an entity or a relationship of ``type_name`` may carry: those its type
        declares, then those its module declares for all its types, then those of the core.
        A name that stands in two of them is read as the nearer one says."""
        scopes = [type_name]
        if "." in type_name:
            scopes.append(f"{type_name.partition('.')[0]}.*")
        scopes.append("")
        found: dict[str, Property] = {}
        for of in scopes:
            for p in self.properties.get(of, ()):
                found.setdefault(p.name, p)
        return tuple(found.values())

    def event_days(self, type_name: str) -> Tuple[Property, ...]:
        """The properties an event of this type is dated by, in the order they are asked: the
        core's first, then the type's own, then its module's for all its types."""
        scopes = ["", type_name]
        if "." in type_name:
            scopes.append(f"{type_name.partition('.')[0]}.*")
        return tuple(
            p for of in scopes for p in self.properties.get(of, ()) if p.role == "event_day"
        )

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
        parent = self.core_relationships.get(t.core) if t.core else None
        if parent is None or a is None or b is None:
            return True
        first, second = (b, a) if t.inverse else (a, b)
        if not parent.same_core_type:
            return first.core in parent.from_types and second.core in parent.to_types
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


def _check_name(name: str, prefix: str | None) -> None:
    if not _NAME.fullmatch(name):
        raise TypeRegistryError(f"type name {name!r} does not match {NAME_PATTERN}")
    owner = name.partition(".")[0] if "." in name else None
    if owner != prefix:
        expected = f"start with {prefix + '.'!r}" if prefix else "have no prefix"
        raise TypeRegistryError(f"type name {name!r} must {expected}")


def _check_thing(t: EntityType, prefix: str | None, core: Mapping[str, CoreType]) -> None:
    _check_name(t.name, prefix)
    for part in ("label", "plural", "definition", "is_not", "same_when"):
        if not getattr(t, part).strip():
            raise TypeRegistryError(f"kind {t.name!r} has no {part}")
    if len(t.examples) < 2 or not t.counter_examples:
        raise TypeRegistryError(f"kind {t.name!r} needs two examples and a counter-example")
    if not t.origins or not t.origins <= ORIGINS:
        raise TypeRegistryError(f"kind {t.name!r} names no origin or an unknown one")
    if t.core not in core:
        raise TypeRegistryError(f"entity type {t.name!r} names no core type: one of {sorted(core)}")


def _check_link(
    t: RelationshipType,
    prefix: str | None,
    things: Mapping[str, EntityType],
    core: Mapping[str, CoreRelationship],
) -> None:
    _check_name(t.name, prefix)
    for part in ("label", "inverse_label", "definition", "is_not"):
        if not getattr(t, part).strip():
            raise TypeRegistryError(f"link type {t.name!r} has no {part}")
    if t.edge_class not in EDGE_CLASSES:
        raise TypeRegistryError(f"link type {t.name!r}: unknown edge class {t.edge_class!r}")
    if t.core and t.core not in core:
        raise TypeRegistryError(f"relationship type {t.name!r}: unknown core {t.core!r}")
    if not t.origins or not t.origins <= ORIGINS:
        raise TypeRegistryError(f"link type {t.name!r} names no origin or an unknown one")
    unknown = sorted((t.from_types | t.to_types) - set(things))
    if unknown:
        raise TypeRegistryError(f"link type {t.name!r} names unknown kinds {unknown}")
    _check_ends(t, things, core)


def _check_ends(
    t: RelationshipType, things: Mapping[str, EntityType], core: Mapping[str, CoreRelationship]
) -> None:
    """The declared ends must be of core types that the core parent runs between."""
    if not t.core:
        return
    first, second = (t.to_types, t.from_types) if t.inverse else (t.from_types, t.to_types)
    parent = core[t.core]
    a, b = ({things[n].core for n in side} for side in (first, second))
    if parent.same_core_type:
        if a and b and (len(a | b) > 1):
            raise TypeRegistryError(
                f"relationship type {t.name!r}: {t.core} holds between two of one core type, "
                f"not {sorted(a)} and {sorted(b)}"
            )
        return
    wrong = sorted((a - parent.from_types) | (b - parent.to_types))
    if wrong:
        raise TypeRegistryError(
            f"relationship type {t.name!r}: {t.core} does not run between these core types: "
            f"{wrong}"
        )


def _icon_holds(look: Look, where: str) -> None:
    """Refuse an icon that is not what it says: a picture of a kind that is allowed, no heavier
    than allowed, named by the hash of its own content, and a drawing where its form draws it.
    The platform gives an icon out under the media type and the name stored with it, so nothing
    but a checked picture may be stored."""
    if look.icon_disc:
        try:
            middle = float(look.icon_disc)
        except ValueError:
            middle = 0.0
        if look.icon_form != "on_disc" or not 0 < middle < 10_000:
            raise TypeRegistryError(f"{where}: icon_disc is the middle of a drawing laid on a disc")
    if not look.icon_data:
        if look.icon_media or look.icon_sha:
            raise TypeRegistryError(f"{where}: an icon's media type and hash come with its file")
        return
    try:
        raw = base64.b64decode(look.icon_data, validate=True)
    except ValueError as exc:
        raise TypeRegistryError(f"{where}: the icon is not a file in base64") from exc
    if look.icon_media not in ICON_MEDIA.values() or not 0 < len(raw) <= ICON_BYTES:
        raise TypeRegistryError(
            f"{where}: an icon is a PNG or an SVG of at most {ICON_BYTES} bytes"
        )
    if look.icon_sha != hashlib.sha256(raw).hexdigest():
        raise TypeRegistryError(f"{where}: the icon is not the file its hash names")
    if look.icon_form in ("lines", "on_disc") and look.icon_media != "image/svg+xml":
        raise TypeRegistryError(f"{where}: only a drawing (SVG) is shown as {look.icon_form}")


def _known_pairs(
    modules: Sequence[Module], things: Mapping[str, EntityType]
) -> Tuple[KnownPair, ...]:
    """The declared pairs, checked, each with the smaller id first: two different ids, one of
    the two kinds, a reason, and no pair twice. And the kinds of one family state one rule for a
    reader, or none."""
    rules: dict[str, set[str]] = {}
    for one in things.values():
        if one.same_by_reading.strip():
            rules.setdefault(one.compared_as, set()).add(one.same_by_reading.strip())
    for family, stated in sorted(rules.items()):
        if len(stated) > 1:
            raise TypeRegistryError(
                f"the kinds compared as {family!r} state different rules in same_by_reading: "
                "they are compared as one kind, so they state one rule"
            )
    found: dict[tuple[str, str], KnownPair] = {}
    for module in modules:
        for pair in module.known_pairs:
            where = f"known pair of {module.name}, {pair.a!r} and {pair.b!r}"
            if not (isinstance(pair.a, str) and isinstance(pair.b, str)) or not (
                pair.a.strip() and pair.b.strip() and pair.a != pair.b
            ):
                raise TypeRegistryError(f"{where}: a pair is two different ids")
            if pair.kind not in KNOWN_PAIR_KINDS or not str(pair.why).strip():
                raise TypeRegistryError(
                    f"{where}: it is {' or '.join(KNOWN_PAIR_KINDS)}, and says why"
                )
            a, b = sorted((pair.a, pair.b))
            if (a, b) in found:
                raise TypeRegistryError(f"{where} is declared twice")
            found[a, b] = KnownPair(a, b, pair.kind, pair.why)
    return tuple(found[key] for key in sorted(found))


def _looks(
    modules: Sequence[Module], things: Mapping[str, EntityType]
) -> tuple[dict[str, Look], Tuple[Look, ...]]:
    """The declared looks, checked: the look of a type names an entity type of the module that
    declares it, with a colour, a border, a shape and a size; a look by the beginning of an id
    is for all of a vertical's types; no type and no beginning has two; an icon says its form."""
    by_type: dict[str, Look] = {}
    by_id: dict[str, Look] = {}
    for module in modules:
        for look in module.looks:
            where = f"look of {look.type}{' ' + look.id_prefix if look.id_prefix else ''}"
            for colour in (look.colour, look.border):
                if colour and not _COLOUR.fullmatch(colour):
                    raise TypeRegistryError(f"{where}: a colour is written #rrggbb")
            if look.shape and look.shape not in LOOK_SHAPES:
                raise TypeRegistryError(f"{where}: its shape is one of {', '.join(LOOK_SHAPES)}")
            if look.icon_form not in ICON_FORMS or bool(look.icon or look.icon_data) != bool(
                look.icon_form
            ):
                raise TypeRegistryError(
                    f"{where}: an icon says its form, one of "
                    f"{', '.join(f for f in ICON_FORMS if f)}, and a form has an icon"
                )
            _icon_holds(look, where)
            if look.id_prefix:
                if look.type != f"{module.name}.*" or module.name in (CORE, PLATFORM):
                    raise TypeRegistryError(
                        f"{where}: a look by the beginning of an id is of all the types of the "
                        "vertical that declares it"
                    )
                if not _ID_PREFIX.fullmatch(look.id_prefix):
                    raise TypeRegistryError(
                        f"{where}: the beginning of an id names a catalogue's own entities, as "
                        "in object:stix:, and no other node of the graph"
                    )
                if look.colour or look.border or look.size or not look.icon_form:
                    raise TypeRegistryError(
                        f"{where}: a look by the beginning of an id is an icon, and may say a "
                        "shape; the colour and the size are the type's"
                    )
                if look.id_prefix in by_id:
                    raise TypeRegistryError(f"{where} is declared twice")
                by_id[look.id_prefix] = look
                continue
            prefix = look.type.partition(".")[0] if "." in look.type else PLATFORM
            if look.type not in things or prefix != module.name:
                raise TypeRegistryError(f"{where}: a module declares the look of its own types")
            if not (look.colour and look.border and look.shape) or look.size not in LOOK_SIZES:
                raise TypeRegistryError(
                    f"{where} needs a colour, a border, a shape and a size from "
                    f"{LOOK_SIZES[0]} to {LOOK_SIZES[-1]}"
                )
            if look.type in by_type:
                raise TypeRegistryError(f"{where} is declared twice")
            by_type[look.type] = look
    longest_first = sorted(by_id.values(), key=lambda k: (-len(k.id_prefix), k.id_prefix))
    return by_type, tuple(longest_first)


def _properties(
    modules: Sequence[Module],
    things: Mapping[str, EntityType],
    links: Mapping[str, RelationshipType],
) -> dict[str, Tuple[Property, ...]]:
    """The declared properties by the type they are of, checked: each names a type that is
    declared, by the module that declares the type; only the core declares one for any type; a
    name stands once for a type; the kind is one a surface knows."""
    found: dict[str, list[Property]] = {}
    for module in modules:
        for p in module.properties:
            where = f"property {p.name!r} of {p.type or 'any type'} ({module.name})"
            if not _WORD.fullmatch(p.name) or not str(p.label).strip():
                raise TypeRegistryError(f"{where} needs a name of small letters and a label")
            if p.role not in PROPERTY_ROLES or (p.role == "event_day" and p.kind != "day"):
                raise TypeRegistryError(
                    f"{where}: its role is one of {', '.join(r for r in PROPERTY_ROLES if r)}, "
                    "and a day an event is dated by is of the kind day"
                )
            if p.kind not in PROPERTY_KINDS:
                raise TypeRegistryError(f"{where}: its kind is one of {', '.join(PROPERTY_KINDS)}")
            if not p.type:
                if module.name != CORE:
                    raise TypeRegistryError(f"{where}: only the core declares one for any type")
                if not p.used_for.strip():
                    raise TypeRegistryError(f"{where} says what the platform uses it for")
            elif p.type.endswith(".*"):
                # Only the types of a vertical carry its name in front: the core's and the
                # platform's do not, so "all of them" would name none.
                if p.type[:-2] != module.name or module.name in (CORE, PLATFORM):
                    raise TypeRegistryError(f"{where}: a module declares those of its own types")
            elif p.type not in things and p.type not in links:
                raise TypeRegistryError(f"{where}: no such entity type or relationship type")
            else:
                prefix = p.type.partition(".")[0] if "." in p.type else PLATFORM
                if prefix != module.name and module.name != CORE:
                    raise TypeRegistryError(f"{where}: a module declares those of its own types")
            if any(q.name == p.name for q in found.get(p.type, ())):
                raise TypeRegistryError(f"{where} is declared twice")
            found.setdefault(p.type, []).append(p)
    return {of: tuple(ps) for of, ps in found.items()}


def versions(modules: Sequence[Module]) -> str:
    """The versions of the core and of every module that declares types, as one text: the core,
    the platform's own, then the verticals by name."""
    said = [m for m in modules if m.name == CORE or m.entity_types or m.relationship_types]
    first = [f"{m.name}/{m.version}" for n in (CORE, PLATFORM) for m in said if m.name == n]
    rest = sorted(f"{m.name}/{m.version}" for m in said if m.name not in (CORE, PLATFORM))
    return " ".join([*first, *rest])


def _once(names: Iterable[str], what: str) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise TypeRegistryError(f"{what} {name!r} is declared twice")
        seen.add(name)


def build(modules: Iterable[Module]) -> Registry:
    """The registry of the ontology these modules make together; a bad declaration raises
    :class:`TypeRegistryError` naming it. What follows from the core is worked out here: which
    entity types can harm, and which relationship types lead from what harms to what it bears
    on."""
    given = list(modules)
    names = [m.name for m in given]
    if len(set(names)) != len(names):
        raise TypeRegistryError(f"a module is given twice: {sorted(names)}")
    _once((c.name for m in given for c in m.core_types), "core type")
    _once((c.name for m in given for c in m.core_relationships), "core relationship")
    for m in given:
        numbers = [q.number for q in m.questions]
        twice = sorted({n for n in numbers if numbers.count(n) > 1})
        if twice:
            raise TypeRegistryError(f"question {twice[0]} of {m.name!r} is given twice")
    core_types = {c.name: c for m in given for c in m.core_types}
    core_links = {c.name: c for m in given for c in m.core_relationships}
    for parent in core_links.values():
        unknown = sorted((parent.from_types | parent.to_types) - set(core_types))
        if unknown or parent.harm_at not in ("", "from", "to"):
            raise TypeRegistryError(f"core relationship {parent.name!r} is not well declared")
    things: dict[str, EntityType] = {}
    links: dict[str, RelationshipType] = {}
    for m in given:
        prefix = None if m.name in (CORE, PLATFORM) else m.name
        for thing in m.entity_types:
            _check_thing(thing, prefix, core_types)
            if thing.name in things:
                raise TypeRegistryError(f"kind {thing.name!r} is declared twice")
            things[thing.name] = replace(thing, harmful=core_types[thing.core].harmful)
    for m in given:
        prefix = None if m.name in (CORE, PLATFORM) else m.name
        for link in m.relationship_types:
            _check_link(link, prefix, things, core_links)
            if link.name in links:
                raise TypeRegistryError(f"link type {link.name!r} is declared twice")
            at = core_links[link.core].harm_at if link.core else ""
            bears = (at == "from" and not link.inverse) or (at == "to" and link.inverse)
            links[link.name] = replace(link, bears_on=bears)
    _once((r.name for m in given for r in m.rules), "rule")
    rules = {r.name: r for m in given for r in m.rules}
    for rule in rules.values():
        _once((level.name for level in rule.levels), f"level of rule {rule.name!r}")
        unknown = sorted({level.core for level in rule.levels} - set(core_links))
        if unknown or not rule.levels or rule.steps < 1 or not rule.definition.strip():
            raise TypeRegistryError(
                f"rule {rule.name!r} is not well declared: it needs a definition, a level, at "
                f"least one step, and core relationships that exist{unknown or ''}"
            )
        if rule.name not in WORKED_OUT:
            raise TypeRegistryError(
                f"no code works out a rule {rule.name!r}: there is {', '.join(WORKED_OUT)}"
            )
        known_levels, steps = WORKED_OUT[rule.name]
        declared_levels = sorted(level.name for level in rule.levels)
        if declared_levels != sorted(known_levels) or rule.steps != steps:
            raise TypeRegistryError(
                f"rule {rule.name!r} has the levels {', '.join(known_levels)}, in any order, "
                f"and {steps} step(s): that is what the code works out"
            )
        if not rule.says.strip():
            raise TypeRegistryError(f"rule {rule.name!r} says in which words it is told")
    _once((k.name for m in given for k in m.source_kinds), "kind of source")
    kinds = {k.name: k for m in given for k in m.source_kinds}
    for kind in kinds.values():
        if not _WORD.fullmatch(kind.name) or not kind.label.strip() or not kind.definition.strip():
            raise TypeRegistryError(
                f"kind of source {kind.name!r} needs a name of small letters, a label and a "
                "definition"
            )
    return Registry(
        things,
        links,
        versions(given),
        core_types,
        core_links,
        {m.name: m.questions for m in given if m.questions},
        {m.name: m.version for m in given},
        rules,
        kinds,
        _properties(given, things, links),
        *_looks(given, things),
        _known_pairs(given, things),
    )


def competency_questions() -> dict[str, tuple[CompetencyQuestion, ...]]:
    """The questions each module of the ontology must answer, by its name."""
    return dict(registry().questions)


def registry() -> Registry:
    """The ontology this process reads: what the database holds, and for a process with no
    database or an installation that has loaded none yet, what the package ships
    (:func:`podcast_scraper.ontology.current`)."""
    from podcast_scraper import ontology

    return ontology.current()
