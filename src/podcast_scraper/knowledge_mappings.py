"""How each source's own words are read in the ontology's terms: mappings, as data.

A mapping belongs to a reader. It says which entity type a source's kind of object becomes, which
relationship type its relationship words and reference fields become, which scheme its numbers
are of, which word of ours stands for a code of its own, and, in ``states``, every entity type
and relationship type the reader may state at all. The reader is code: it knows the file format.
What the file's words mean is here, in the database (``knowledge_mappings``), which is what the
platform reads. Each module brings the mappings of its own readers as a file (``mappings.yaml``
in its package): together they are the seed an installation is filled from. An installation
loads a mapping of its own, or its own version of one, by command.

What a reader states is checked against its mapping (:func:`check`): a type the mapping does not
declare is refused, so the mapping is the whole truth about what a source can put into the
knowledge base. Each release records the version of the reader and of the mapping it was read
with.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

import yaml
from sqlalchemy import delete, insert, select, update
from sqlalchemy.engine import Connection

logger = logging.getLogger(__name__)

#: The kinds of term a mapping holds, and what each maps to.
ENTITY_TYPE, RELATIONSHIP_TYPE, REFERENCE = "entity_type", "relationship_type", "reference"
IDENTIFIER_SCHEME, WORD = "identifier_scheme", "word"
STATES_ENTITY, STATES_RELATIONSHIP = "states_entity_type", "states_relationship_type"
OTHER_RELATIONSHIP = "other_relationship"
KINDS = (
    ENTITY_TYPE,
    RELATIONSHIP_TYPE,
    REFERENCE,
    IDENTIFIER_SCHEME,
    WORD,
    STATES_ENTITY,
    STATES_RELATIONSHIP,
    OTHER_RELATIONSHIP,
)
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,99}")
_VERSION = re.compile(r"\d+(\.\d+)*")


class MappingError(ValueError):
    """A mapping is not usable, or a reader stated what its mapping does not declare."""


@dataclass(frozen=True)
class SourceMapping:
    """One reader's mapping, as it is written."""

    name: str
    version: str
    about: str = ""
    #: A source's kind of object, by the entity type it becomes.
    entity_types: Mapping[str, str] = field(default_factory=dict)
    #: A source's relationship word, by the relationship type it becomes.
    relationship_types: Mapping[str, str] = field(default_factory=dict)
    #: A field that refers to another object, by the relationship type it states.
    references: Mapping[str, str] = field(default_factory=dict)
    #: A source's name for a numbering, by the identifier scheme it is.
    identifier_schemes: Mapping[str, str] = field(default_factory=dict)
    #: A code of the source, by the word that stands for it in a label or a property.
    words: Mapping[str, str] = field(default_factory=dict)
    #: What a relationship word the mapping does not know is stored as, with its own word kept.
    other_relationship: str = ""
    #: More entity types and relationship types the reader may state, beside those above.
    states_entity_types: frozenset[str] = frozenset()
    states_relationship_types: frozenset[str] = frozenset()
    sha256: str = field(default="", compare=False)

    @property
    def entity_types_stated(self) -> frozenset[str]:
        """Every entity type the reader may state."""
        return self.states_entity_types | frozenset(self.entity_types.values())

    @property
    def relationship_types_stated(self) -> frozenset[str]:
        """Every relationship type the reader may state."""
        other = {self.other_relationship} if self.other_relationship else set()
        return (
            self.states_relationship_types
            | frozenset(self.relationship_types.values())
            | frozenset(self.references.values())
            | frozenset(other)
        )

    def terms(self) -> list[tuple[str, str, str]]:
        """``(kind, term, maps_to)`` for every term, in the order written: what is stored."""
        out: list[tuple[str, str, str]] = []
        for kind, given in (
            (ENTITY_TYPE, self.entity_types),
            (RELATIONSHIP_TYPE, self.relationship_types),
            (REFERENCE, self.references),
            (IDENTIFIER_SCHEME, self.identifier_schemes),
            (WORD, self.words),
        ):
            out += [(kind, term, to) for term, to in given.items()]
        if self.other_relationship:
            out.append((OTHER_RELATIONSHIP, "*", self.other_relationship))
        out += [(STATES_ENTITY, name, name) for name in sorted(self.states_entity_types)]
        out += [(STATES_RELATIONSHIP, n, n) for n in sorted(self.states_relationship_types)]
        return out


def _table(value: Any, where: str, key: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and k and v for k, v in value.items()
    ):
        raise MappingError(f"{where}: {key} is a table of words")
    return dict(value)


def _names(value: Any, where: str, key: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise MappingError(f"{where}: {key} is a list of names")
    return frozenset(value)


def _one(doc: Any, source: str) -> SourceMapping:
    where = source
    if not isinstance(doc, dict) or not isinstance(doc.get("name"), str):
        raise MappingError(f"{where}: a mapping names its reader")
    where = f"{source}, mapping {doc['name']}"
    known = {
        "name",
        "version",
        "about",
        "entity_types",
        "relationship_types",
        "references",
        "identifier_schemes",
        "words",
        "other_relationship",
        "states",
    }
    unknown = sorted(set(doc) - known)
    if unknown:
        raise MappingError(f"{where}: unknown {', '.join(unknown)}")
    if not _NAME.fullmatch(doc["name"]):
        raise MappingError(f"{where}: the name is small letters, digits and hyphens")
    version = doc.get("version")
    if isinstance(version, int) and not isinstance(version, bool):
        version = str(version)
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise MappingError(
            f"{where}: version {version!r} is not whole numbers with dots between, in quotes"
        )
    states = doc.get("states") or {}
    if not isinstance(states, dict) or set(states) - {"entity_types", "relationship_types"}:
        raise MappingError(f"{where}: states holds entity_types and relationship_types")
    other = doc.get("other_relationship") or ""
    if not isinstance(other, str) or not isinstance(doc.get("about") or "", str):
        raise MappingError(f"{where}: other_relationship and about are texts")
    if doc.get("relationship_types") and not other:
        raise MappingError(
            f"{where}: other_relationship says what a relationship word the table does not know "
            "is stored as; a mapping with relationship_types names one"
        )
    schemes = _table(doc.get("identifier_schemes"), where, "identifier_schemes")
    if any(key != key.lower() for key in schemes):
        raise MappingError(f"{where}: a name in identifier_schemes is written in small letters")
    found = SourceMapping(
        name=doc["name"],
        version=version,
        about=doc.get("about") or "",
        entity_types=_table(doc.get("entity_types"), where, "entity_types"),
        relationship_types=_table(doc.get("relationship_types"), where, "relationship_types"),
        references=_table(doc.get("references"), where, "references"),
        identifier_schemes=schemes,
        words=_table(doc.get("words"), where, "words"),
        other_relationship=other,
        states_entity_types=_names(states.get("entity_types"), where, "states.entity_types"),
        states_relationship_types=_names(
            states.get("relationship_types"), where, "states.relationship_types"
        ),
    )
    return replace(found, sha256=sha_of(found))


def parse(text: str, source: str = "a file of mappings") -> list[SourceMapping]:
    """The mappings a text (YAML) holds. What it may not say is refused naming it."""
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise MappingError(f"{source} is not YAML: {exc}") from exc
    if (
        not isinstance(doc, dict)
        or set(doc) != {"mappings"}
        or not isinstance(doc["mappings"], list)
    ):
        raise MappingError(f"{source} holds one list, `mappings`")
    found = [_one(each, source) for each in doc["mappings"]]
    names = [m.name for m in found]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise MappingError(f"{source}: written twice: {', '.join(twice)}")
    return found


def read(path: Path) -> list[SourceMapping]:
    """The mappings a file holds."""
    try:
        return parse(path.read_text("utf-8"), path.name)
    except (OSError, UnicodeDecodeError) as exc:
        raise MappingError(f"{path}: {exc}") from exc


def seed() -> list[SourceMapping]:
    """What an installation is filled from: the mappings its modules bring, each for its own
    readers. The platform itself ships none: it has no reader of its own."""
    from podcast_scraper.extensions import load_extensions

    found: list[SourceMapping] = []
    for extension in sorted(load_extensions(), key=lambda e: e.name):
        for path in getattr(extension, "mappings", ()):
            found += read(Path(path))
    names = [m.name for m in found]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise MappingError(f"a mapping is shipped twice: {', '.join(twice)}")
    return found


def sha_of(mapping: SourceMapping) -> str:
    """Of what the mapping says, whatever way it is written: its name, version, and its terms in
    their order. Two texts that say the same are the same mapping."""
    said = json.dumps(document(mapping), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(said.encode("utf-8")).hexdigest()


def as_file(mappings: Sequence[SourceMapping]) -> str:
    """The mappings as a file that :func:`parse` reads: what `mappings show <name>` prints, to
    start a version of one's own from."""
    out = []
    for m in mappings:
        doc: dict[str, Any] = {"name": m.name, "version": m.version}
        if m.about:
            doc["about"] = m.about
        for key, table in (
            ("entity_types", m.entity_types),
            ("relationship_types", m.relationship_types),
            ("references", m.references),
            ("identifier_schemes", m.identifier_schemes),
            ("words", m.words),
        ):
            if table:
                doc[key] = dict(table)
        if m.other_relationship:
            doc["other_relationship"] = m.other_relationship
        states = {
            "entity_types": sorted(m.states_entity_types),
            "relationship_types": sorted(m.states_relationship_types),
        }
        if any(states.values()):
            doc["states"] = {k: v for k, v in states.items() if v}
        out.append(doc)
    text: str = yaml.safe_dump({"mappings": out}, sort_keys=False, allow_unicode=True, width=100)
    return text


def document(mapping: SourceMapping) -> dict[str, Any]:
    """The mapping as plain data, as it is kept whole for each version."""
    return {
        "name": mapping.name,
        "version": mapping.version,
        "about": mapping.about,
        "terms": [list(term) for term in mapping.terms()],
    }


# --- In the database: what the platform reads. ---

#: How long a process keeps the mappings it read before it looks again.
KEEP_SECONDS = 30.0
#: When they were read, what was read, and whether the database gave them.
_kept: Optional[tuple[float, dict[str, SourceMapping], bool]] = None
#: The mappings a write names for the reader it runs and the check that follows (:func:`within`).
_named: ContextVar[Optional[Mapping[str, SourceMapping]]] = ContextVar(
    "mappings_named", default=None
)
#: Who loaded what a fill loads. What anybody else loaded is theirs: a fill leaves it.
PLATFORM = "the platform"


def _first_line(exc: BaseException) -> str:
    return (str(exc) or type(exc).__name__).splitlines()[0]


def stored(conn: Connection) -> list[SourceMapping]:
    """The mappings the database holds, by name."""
    from podcast_scraper.db import schema as t

    terms: dict[str, list[tuple[str, str, str]]] = {}
    rows = conn.execute(
        select(t.knowledge_mapping_terms).order_by(t.knowledge_mapping_terms.c.position)
    ).mappings()
    for row in rows:
        terms.setdefault(row["mapping"], []).append((row["kind"], row["term"], row["maps_to"]))
    out = []
    held = conn.execute(select(t.knowledge_mappings).order_by(t.knowledge_mappings.c.name))
    for row in held.mappings():
        by_kind: dict[str, dict[str, str]] = {kind: {} for kind in KINDS}
        for kind, term, to in terms.get(row["name"], []):
            by_kind[kind][term] = to
        out.append(
            SourceMapping(
                name=row["name"],
                version=row["version"],
                about=row["about"],
                entity_types=by_kind[ENTITY_TYPE],
                relationship_types=by_kind[RELATIONSHIP_TYPE],
                references=by_kind[REFERENCE],
                identifier_schemes=by_kind[IDENTIFIER_SCHEME],
                words=by_kind[WORD],
                other_relationship=by_kind[OTHER_RELATIONSHIP].get("*", ""),
                states_entity_types=frozenset(by_kind[STATES_ENTITY]),
                states_relationship_types=frozenset(by_kind[STATES_RELATIONSHIP]),
                sha256=row["sha256"],
            )
        )
    return out


def _alone(conn: Connection) -> None:
    """Hold the other writers of reference knowledge off until this transaction ends."""
    from podcast_scraper.db import knowledge_store

    knowledge_store.lock_writes(conn)


def _number(version: str) -> tuple[int, ...]:
    return tuple(int(p) for p in version.split("."))


def unmet(mapping: SourceMapping, types: Any) -> list[str]:
    """Why the mapping does not fit this ontology: each type it maps to that the ontology does
    not hold, or that a dataset may not state."""
    from podcast_scraper.knowledge_types import REFERENCE

    out = []
    for what, named, known in (
        ("entity type", mapping.entity_types_stated, types.entity_types),
        ("relationship type", mapping.relationship_types_stated, types.relationship_types),
    ):
        unknown = sorted(set(named) - set(known))
        if unknown:
            out.append(f"{what}s the ontology does not hold: {', '.join(unknown)}")
        closed = sorted(n for n in named if n in known and REFERENCE not in known[n].origins)
        if closed:
            out.append(f"{what}s that no dataset may state: {', '.join(closed)}")
    return out


def _fits(conn: Connection, mapping: SourceMapping) -> None:
    """Refuse a mapping that maps to a type the ontology does not hold, or one that no dataset
    may state."""
    from podcast_scraper import ontology
    from podcast_scraper.knowledge_types import build

    held = ontology.stored(conn)
    why = unmet(mapping, build(held if held else ontology.seed()))
    if why:
        raise MappingError(f"mapping {mapping.name!r} maps to {'; and to '.join(why)}")


def owners(conn: Connection) -> dict[str, str]:
    """Who loaded each mapping the database holds."""
    from podcast_scraper.db.schema import knowledge_mappings as t

    return {name: by for name, by in conn.execute(select(t.c.name, t.c.loaded_by))}


def _texts_of(conn: Connection, mapping: SourceMapping) -> list[str]:
    """The sha of every text that was loaded under this mapping's name and version."""
    from podcast_scraper.db.schema import knowledge_mapping_versions as versions

    kept = select(versions.c.sha256).where(
        versions.c.mapping == mapping.name, versions.c.version == mapping.version
    )
    return list(conn.execute(kept).scalars())


def _write(conn: Connection, mapping: SourceMapping, by: str) -> None:
    from podcast_scraper.db import schema as t

    conn.execute(delete(t.knowledge_mappings).where(t.knowledge_mappings.c.name == mapping.name))
    conn.execute(
        insert(t.knowledge_mappings).values(
            name=mapping.name,
            version=mapping.version,
            about=mapping.about,
            sha256=mapping.sha256,
            loaded_by=by,
        )
    )
    rows = [
        {"mapping": mapping.name, "kind": kind, "term": term, "maps_to": to, "position": position}
        for position, (kind, term, to) in enumerate(mapping.terms(), 1)
    ]
    if rows:
        conn.execute(insert(t.knowledge_mapping_terms), rows)
    versions = t.knowledge_mapping_versions
    if mapping.sha256 not in _texts_of(conn, mapping):
        conn.execute(
            insert(versions).values(
                mapping=mapping.name,
                version=mapping.version,
                sha256=mapping.sha256,
                document=document(mapping),
                loaded_by=by,
            )
        )


def load(conn: Connection, mapping: SourceMapping, *, by: str) -> bool:
    """Put a mapping into the database, in place of the one there was; whether anything was
    written. A load replaces the mapping whole. The same mapping again writes nothing. A person's
    changed mapping carries a new version; every text is kept, with who loaded it. One that maps
    to a type the ontology does not hold is refused. What ``by`` loads is theirs from then on: a
    fill leaves it as it is."""
    _alone(conn)
    before = next((m for m in stored(conn) if m.name == mapping.name), None)
    if before is not None and before.sha256 == mapping.sha256:
        return False
    # A person picks another number for another text. The build's own fill is never refused for
    # a number: a person's text and a later build's may have claimed the same one.
    same_version = before is not None and before.version == mapping.version
    others = [sha for sha in _texts_of(conn, mapping) if sha != mapping.sha256]
    if by != PLATFORM and (same_version or others):
        raise MappingError(
            f"mapping {mapping.name!r} is changed and still says version {mapping.version}: "
            "a changed mapping carries a new version"
        )
    _fits(conn, mapping)
    _write(conn, mapping, by)
    forget()
    return True


def _lacking(conn: Connection, wanted: Sequence[SourceMapping]) -> list[SourceMapping]:
    """The seed's mappings that the database does not hold, or holds as the platform loaded an
    earlier build's. One that a person loaded is theirs, whatever its version says."""
    held, whose = {m.name: m for m in stored(conn)}, owners(conn)
    return [
        m
        for m in wanted
        if m.name not in held or (whose[m.name] == PLATFORM and held[m.name].sha256 != m.sha256)
    ]


def kept(conn: Connection) -> list[str]:
    """The mappings a person loaded that the seed writes differently: theirs are kept."""
    held, whose = {m.name: m for m in stored(conn)}, owners(conn)
    return sorted(
        m.name
        for m in seed()
        if m.name in held and whose[m.name] != PLATFORM and held[m.name].sha256 != m.sha256
    )


def ensure(conn: Connection) -> list[str]:
    """Fill the database from the seed: the names of the mappings that were loaded. One the
    database lacks is loaded; one the platform loaded from an earlier build is replaced by this
    build's. One that a person loaded is left as it is (:func:`kept`), and so is one the seed
    does not know."""
    wanted = seed()
    if not _lacking(conn, wanted):
        return []
    _alone(conn)
    return [m.name for m in _lacking(conn, wanted) if load(conn, m, by=PLATFORM)]


def reset(conn: Connection, name: str) -> bool:
    """Give a mapping back to the build: the shipped one takes the place of a person's, and
    follows later builds again. Whether anything was written. Refused for a mapping the build
    does not ship."""
    from podcast_scraper.db.schema import knowledge_mappings as t

    shipped = next((m for m in seed() if m.name == name), None)
    if shipped is None:
        raise MappingError(f"this build ships no mapping {name!r}: there is nothing to go back to")
    _alone(conn)
    before = next((m for m in stored(conn) if m.name == name), None)
    if before is not None and before.sha256 == shipped.sha256:
        if owners(conn)[name] == PLATFORM:
            return False
        conn.execute(update(t).where(t.c.name == name).values(loaded_by=PLATFORM))
        return True
    _fits(conn, shipped)
    _write(conn, shipped, PLATFORM)
    forget()
    return True


def forget() -> None:
    """Read the mappings again at the next question: after a load, and between tests."""
    global _kept
    _kept = None


def _from_database() -> Optional[dict[str, SourceMapping]]:
    from podcast_scraper.db import engines

    for opened in (engines.corpus_ro_engine, engines.pipeline_rw_engine):
        try:
            engine = opened()
        except engines.DatabaseNotConfigured:
            continue
        with engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
            with conn.begin():
                found = stored(conn)
        return {m.name: m for m in found} if found else None
    return None


@contextmanager
def within(mappings: Mapping[str, SourceMapping]) -> Iterator[None]:
    """Name the mappings for everything called inside: the reader that is run and the check of
    what it stated read the same ones, and a write reads those of its own database."""
    token = _named.set(mappings)
    try:
        yield
    finally:
        _named.reset(token)


def current() -> Mapping[str, SourceMapping]:
    """The mappings this process reads, by name: what the database holds; for a process with no
    database, or an installation that has loaded none yet, what it would be filled from. A
    database that is there and cannot be read keeps the mappings it gave last, and says so."""
    global _kept
    named = _named.get()
    if named is not None:
        return named
    now = time.monotonic()
    if _kept is not None and now - _kept[0] < KEEP_SECONDS:
        return _kept[1]
    try:
        found = _from_database()
    except Exception as exc:  # noqa: BLE001 - a reader goes on with what it has
        logger.warning("mappings: not read from the database (%s)", _first_line(exc))
        if _kept is not None and _kept[2]:
            _kept = (now, _kept[1], True)
            return _kept[1]
        found = None
    _kept = (now, found if found is not None else {m.name: m for m in seed()}, found is not None)
    return _kept[1]


def of(name: str) -> SourceMapping:
    """The mapping of this name; :class:`MappingError` when there is none."""
    found = current().get(name)
    if found is None:
        raise MappingError(f"there is no mapping {name!r}: `knowledge mappings show` lists them")
    return found


def check(
    mapping: SourceMapping, entity_types: Sequence[str], relationship_types: Sequence[str]
) -> None:
    """Refuse what a reader stated and its mapping does not declare."""
    more = sorted(set(entity_types) - mapping.entity_types_stated)
    links = sorted(set(relationship_types) - mapping.relationship_types_stated)
    if more or links:
        raise MappingError(
            f"the reader stated what mapping {mapping.name!r} (version {mapping.version}) does "
            f"not declare: {', '.join([*more, *links])}"
        )
