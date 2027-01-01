"""The ontology as data: modules of types, read from files and kept in the database.

The database is what the platform reads (:func:`stored`). The files beside this module are the
seed an installation is filled from (:func:`shipped`, :func:`ensure`), as a migration creates its
tables: they are data, in the form a person can read and review. An installation may load a
module of its own, or a later version of one, with :func:`load`.

A module is the core (the types every vertical's types extend), the platform's own types, or
the vocabulary of one vertical. Every loaded version is kept whole (``ontology_versions``), so
that what a release was read under can be looked up.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

import yaml
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.knowledge_types import (
    build,
    CompetencyQuestion,
    CORE,
    CoreRelationship,
    CoreType,
    EntityType,
    ICON_BYTES,
    ICON_MEDIA,
    KnownPair,
    Look,
    Module,
    PLATFORM,
    Property,
    Registry,
    RelationshipType,
    Rule,
    RuleLevel,
    SourceKind,
    TypeRegistryError,
)

logger = logging.getLogger(__name__)

#: What the registry works out and a declaration may not say.
_DERIVED = {"harmful", "bears_on"}


def _words(value: Any, where: str, key: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise TypeRegistryError(f"{where}: {key} is a list of words")
    return value


def _only(given: Mapping[str, Any], kind: Any, where: str) -> dict[str, Any]:
    """``given`` as the arguments of ``kind``: a word it does not know is refused by name, and
    so is a value of the wrong form, such as a text where a list is meant."""
    known = {f.name: f for f in fields(kind)}
    derived = _DERIVED if kind in (EntityType, RelationshipType) else set()
    unknown = sorted((set(given) - set(known)) | (set(given) & derived))
    if unknown:
        raise TypeRegistryError(f"{where}: unknown {', '.join(unknown)}")
    out: dict[str, Any] = {}
    for key, value in given.items():
        wanted = str(known[key].type)
        if "frozenset" in wanted:
            out[key] = frozenset(_words(value, where, key))
        elif wanted.startswith(("Tuple", "tuple")):
            out[key] = tuple(_words(value, where, key))
        elif wanted == "bool":
            if not isinstance(value, bool):
                raise TypeRegistryError(f"{where}: {key} is true or false")
            out[key] = value
        elif wanted == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeRegistryError(f"{where}: {key} is a whole number")
            out[key] = value
        else:
            if not isinstance(value, str):
                raise TypeRegistryError(f"{where}: {key} is a text, and is not left empty")
            out[key] = value
    return out


_VERSION = re.compile(r"\d+(\.\d+)*")


def _version(value: Any, where: str) -> str:
    """A version: whole numbers with dots between. YAML reads an unquoted 1.10 as the number
    1.1, so one with a dot is written in quotes."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str) and _VERSION.fullmatch(value):
        return value
    raise TypeRegistryError(
        f"{where}: version {value!r} is not whole numbers with dots between, in quotes"
    )


def parse(text: str, source: str = "") -> Module:
    """A module from its text (YAML). What it must say and does not, or says and may not, is
    refused naming it."""
    where = source or "an ontology module"
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise TypeRegistryError(f"{where} is not YAML: {exc}") from exc
    if not isinstance(doc, dict) or not doc.get("module") or doc.get("version") in (None, ""):
        raise TypeRegistryError(f"{where} names no module or no version")
    if not isinstance(doc["module"], str):
        raise TypeRegistryError(f"{where}: the module's name is a text")
    version = _version(doc["version"], where)
    known = {
        "module",
        "version",
        "title",
        "about",
        "core_types",
        "core_relationships",
        "entity_types",
        "relationship_types",
        "questions",
        "rules",
        "source_kinds",
        "properties",
        "looks",
        "known_pairs",
    }
    unknown = sorted(set(doc) - known)
    if unknown:
        raise TypeRegistryError(f"{where}: unknown {', '.join(unknown)}")
    name = str(doc["module"])

    def each(key: str, kind: Any) -> tuple[Any, ...]:
        rows = doc.get(key) or []
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise TypeRegistryError(f"{where}: {key} is a list of entries")
        try:
            return tuple(
                kind(**_only(r, kind, f"{where}, {key} {r.get('name', '?')}")) for r in rows
            )
        except TypeError as exc:
            raise TypeRegistryError(f"{where}, {key}: {exc}") from exc

    rules = []
    for given in doc.get("rules") or []:
        if not isinstance(given, dict) or not isinstance(given.get("levels"), list):
            raise TypeRegistryError(f"{where}: a rule has a name, a definition and levels")
        at = f"{where}, rule {given.get('name', '?')}"
        levels = tuple(RuleLevel(**_only(lv, RuleLevel, at)) for lv in given["levels"])
        rest = {k: v for k, v in given.items() if k != "levels"}
        try:
            rules.append(Rule(**_only(rest, Rule, at), levels=levels))
        except TypeError as exc:
            raise TypeRegistryError(f"{at}: {exc}") from exc
    return Module(
        name=name,
        version=version,
        title=str(doc.get("title") or ""),
        about=str(doc.get("about") or ""),
        core_types=each("core_types", CoreType),
        core_relationships=each("core_relationships", CoreRelationship),
        entity_types=each("entity_types", EntityType),
        relationship_types=each("relationship_types", RelationshipType),
        questions=each("questions", CompetencyQuestion),
        rules=tuple(rules),
        source_kinds=each("source_kinds", SourceKind),
        properties=each("properties", Property),
        looks=_from_files_only(each("looks", Look), where),
        known_pairs=each("known_pairs", KnownPair),
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def _from_files_only(looks: tuple[Look, ...], where: str) -> tuple[Look, ...]:
    """Refuse a picture written into a module's text: an icon is a file beside the module, which
    :func:`read` looks at before it takes it, and whose media type and hash it works out."""
    for look in looks:
        if look.icon_data or look.icon_media or look.icon_sha:
            raise TypeRegistryError(
                f"{where}: the look of {look.type} writes its icon out; name the icon's file "
                "with `icon` and leave icon_data, icon_media and icon_sha to the platform"
            )
    return looks


def read(path: Path) -> Module:
    """The module a file holds, with the icons its looks name: each is a file beside the
    module's, read into the look itself, so that the database holds the whole of a module. The
    module's hash covers its icons too: a changed picture is a changed module."""
    text = path.read_text("utf-8")
    module = parse(text, path.name)
    if not any(look.icon for look in module.looks):
        return module
    home = path.parent.resolve()
    whole = hashlib.sha256(text.encode("utf-8"))
    looks = []
    for look in module.looks:
        if look.icon:
            file = (home / look.icon).resolve()
            media = ICON_MEDIA.get(file.suffix.lower())
            if home not in file.parents or media is None:
                raise TypeRegistryError(
                    f"{path.name}: the icon {look.icon!r} is a .png or .svg file beside the module"
                )
            try:
                # Looked at before it is read: a pipe would never end, a huge file fill the memory.
                if not file.is_file() or not 0 < file.stat().st_size <= ICON_BYTES:
                    raise TypeRegistryError(
                        f"{path.name}: the icon {look.icon!r} is no file, is empty or is over "
                        f"{ICON_BYTES} bytes"
                    )
                raw = file.read_bytes()
            except OSError as exc:
                raise TypeRegistryError(f"{path.name}: the icon {look.icon!r}: {exc}") from exc
            named = hashlib.sha256(raw)
            whole.update(named.digest())
            look = replace(
                look,
                icon_media=media,
                icon_data=base64.b64encode(raw).decode("ascii"),
                icon_sha=named.hexdigest(),
            )
        looks.append(look)
    return replace(module, looks=tuple(looks), sha256=whole.hexdigest())


def shipped() -> list[Module]:
    """The modules this package ships, the core first: the seed of an installation."""
    files = sorted(Path(__file__).parent.glob("*.yaml"))
    found = [read(path) for path in files]
    return sorted(found, key=lambda m: (m.name != CORE, m.name != PLATFORM, m.name))


def by_name(modules: Sequence[Module], name: str) -> Optional[Module]:
    return next((m for m in modules if m.name == name), None)


def document(module: Module) -> dict[str, Any]:
    """The module as plain data, as it is kept whole for each version."""
    found: dict[str, Any] = json.loads(json.dumps(asdict(module), default=sorted))
    return found


def _extensions() -> list[Module]:
    """The modules that installed extensions bring, each as a file it names
    (``Extension.ontology``)."""
    from podcast_scraper.extensions import load_extensions

    found = []
    for extension in sorted(load_extensions(), key=lambda e: e.name):
        found += [read(Path(path)) for path in getattr(extension, "ontology", ())]
    return found


def seed() -> list[Module]:
    """What an installation is filled from: the shipped modules, and those of its extensions."""
    return [*shipped(), *_extensions()]


# --- In the database: what the platform reads. ---

#: How long a process keeps the ontology it read before it looks again.
KEEP_SECONDS = 30.0
#: When it was read, what was read, and whether the database gave it.
_kept: Optional[tuple[float, Registry, bool]] = None
#: The installed modules' files that a kept ontology was built from, when no database gave it.
_for_modules: tuple[str, ...] = ()
#: What the read that gave the kept ontology could not do (:func:`fault`).
_fault: Optional[str] = None
#: The ontology a write names for everything it calls (:func:`within`).
_named: ContextVar[Optional[Registry]] = ContextVar("ontology_named", default=None)


def _ordered(modules: Sequence[Module]) -> list[Module]:
    return sorted(modules, key=lambda m: (m.name != CORE, m.name != PLATFORM, m.name))


def stored(conn: Connection) -> list[Module]:
    """The modules the database holds, the core first; none when none was loaded."""
    from podcast_scraper.db import schema as t

    def of(table: Any, kind: Any, order: str = "position") -> dict[str, list[Any]]:
        derived = _DERIVED if kind in (EntityType, RelationshipType) else set()
        known = [f.name for f in fields(kind) if f.name not in derived]
        found: dict[str, list[Any]] = {}
        for row in conn.execute(select(table).order_by(table.c[order])).mappings():
            given = {k: row[k] for k in known if k in row and row[k] is not None}
            found.setdefault(row["module"], []).append(kind(**_only(given, kind, row["module"])))
        return found

    core_types = of(t.ontology_core_types, CoreType)
    core_links = of(t.ontology_core_relationships, CoreRelationship)
    things = of(t.ontology_entity_types, EntityType)
    links = of(t.ontology_relationship_types, RelationshipType)
    asked = of(t.ontology_questions, CompetencyQuestion, "number")
    kinds = of(t.ontology_source_kinds, SourceKind)
    said = of(t.ontology_properties, Property)
    drawn = of(t.ontology_looks, Look)
    paired = of(t.ontology_known_pairs, KnownPair)
    rules: dict[str, list[Rule]] = {}
    held = select(t.ontology_rules).order_by(t.ontology_rules.c.position)
    for row in conn.execute(held).mappings():
        levels = tuple(RuleLevel(**level) for level in row["levels"])
        rules.setdefault(row["module"], []).append(
            Rule(row["name"], row["definition"], row["says"], row["steps"], levels)
        )
    rows = conn.execute(select(t.ontology_modules)).mappings()
    return _ordered(
        [
            Module(
                name=row["name"],
                version=row["version"],
                title=row["title"],
                about=row["about"],
                core_types=tuple(core_types.get(row["name"], ())),
                core_relationships=tuple(core_links.get(row["name"], ())),
                entity_types=tuple(things.get(row["name"], ())),
                relationship_types=tuple(links.get(row["name"], ())),
                questions=tuple(asked.get(row["name"], ())),
                rules=tuple(rules.get(row["name"], ())),
                source_kinds=tuple(kinds.get(row["name"], ())),
                properties=tuple(said.get(row["name"], ())),
                looks=tuple(drawn.get(row["name"], ())),
                known_pairs=tuple(paired.get(row["name"], ())),
                sha256=row["sha256"],
            )
            for row in rows
        ]
    )


def _alone(conn: Connection) -> None:
    """Hold the other writers of reference knowledge off until this transaction ends: the types
    do not change under a load of a dataset, and two processes do not fill the ontology at once."""
    from podcast_scraper.db import knowledge_store

    knowledge_store.lock_writes(conn)


def _number(version: str) -> tuple[int, ...]:
    """A version as numbers: 1.10 is later than 1.9."""
    return tuple(int(p) for p in version.split("."))


def _in_use(conn: Connection, registry: Registry) -> None:
    """Refuse an ontology that does not hold a type which a dataset states something of today:
    what those statements mean would be lost with it. What a dataset no longer states is history,
    and the version of the ontology it was read under is kept whole."""
    from podcast_scraper.db import schema as t

    things, said, claims = t.dataset_entities, t.assertions, t.claims
    stated = (
        (
            select(things.c.entity_type, func.count())
            .where(things.c.until_ordinal.is_(None))
            .group_by(things.c.entity_type),
            registry.entity_types,
            "entities",
        ),
        (
            select(claims.c.type, func.count())
            .select_from(said.join(claims, claims.c.claim_id == said.c.claim_id))
            .where(said.c.until_ordinal.is_(None))
            .group_by(claims.c.type),
            registry.relationship_types,
            "relationships",
        ),
    )
    for asked, known, what in stated:
        gone = {str(name): int(count) for name, count in conn.execute(asked) if name not in known}
        if gone:
            raise TypeRegistryError(
                f"the ontology would not hold types that stored {what} are of: "
                + ", ".join(f"{name} ({count})" for name, count in sorted(gone.items()))
            )


def _mapped(conn: Connection, registry: Registry) -> None:
    """Refuse an ontology that does not hold a type which a mapping maps to: the reader of that
    mapping could state nothing that is stored. Looked at are the mappings the database holds
    after its next fill: a person's as they are, the others as this build ships them."""
    from podcast_scraper import knowledge_mappings as km

    held, whose = {m.name: m for m in km.stored(conn)}, km.owners(conn)
    after = {m.name: m for m in km.seed()}
    after.update({n: m for n, m in held.items() if whose[n] != km.PLATFORM or n not in after})
    for name in sorted(after):
        why = km.unmet(after[name], registry)
        if why:
            raise TypeRegistryError(
                f"the mapping {name!r} maps to {'; and to '.join(why)}: load a mapping without "
                "them first"
            )


def _checked(conn: Connection, registry: Registry) -> None:
    """The two checks of an ontology against what the database holds: the types that datasets
    state something of today, and the types that mappings map to."""
    _in_use(conn, registry)
    _mapped(conn, registry)


def _rows(module: Module, things: Sequence[Any]) -> list[dict[str, Any]]:
    """Declarations as rows, in the order the module lists them: what the registry works out is
    not stored, a set is a sorted list, and a relationship type that extends no core one says so
    with no value."""
    out = []
    for position, thing in enumerate(things, 1):
        row: dict[str, Any] = {"module": module.name, "position": position}
        for key, value in asdict(thing).items():
            if key in _DERIVED and isinstance(thing, (EntityType, RelationshipType)):
                continue
            if isinstance(value, (set, frozenset)):
                value = sorted(value)
            elif isinstance(value, tuple):
                value = list(value)
            row[key] = value
        if isinstance(thing, RelationshipType) and not thing.core:
            row["core"] = None
        out.append(row)
    return out


def _texts_of(conn: Connection, module: Module) -> list[str]:
    """The sha of every text that was loaded under this module's name and version."""
    from podcast_scraper.db import schema as t

    kept = select(t.ontology_versions.c.sha256).where(
        t.ontology_versions.c.module == module.name,
        t.ontology_versions.c.version == module.version,
    )
    return list(conn.execute(kept).scalars())


def _may_replace(conn: Connection, before: Optional[Module], module: Module) -> None:
    """Refuse a person's text that claims a version another text has or had: they pick another
    number. The build's own fill is never refused for a number: a person's text and a later
    build's may have claimed the same one, and a fill that stopped there would stop every
    write. Every text is kept, with who loaded it and when."""
    held = before is not None and before.version == module.version
    others = [sha for sha in _texts_of(conn, module) if sha != module.sha256]
    if (held and before is not None and before.sha256 != module.sha256) or others:
        raise TypeRegistryError(
            f"module {module.name!r} is changed and still says version {module.version}: "
            "a changed module carries a new version"
        )


def _write(conn: Connection, module: Module, by: str) -> None:
    """The module's rows in place of those there were, and its version kept whole. No check."""
    from podcast_scraper.db import schema as t

    conn.execute(delete(t.ontology_modules).where(t.ontology_modules.c.name == module.name))
    conn.execute(
        insert(t.ontology_modules).values(
            name=module.name,
            version=module.version,
            title=module.title,
            about=module.about,
            sha256=module.sha256,
            loaded_by=by,
        )
    )
    for table, things in (
        (t.ontology_core_types, module.core_types),
        (t.ontology_core_relationships, module.core_relationships),
        (t.ontology_entity_types, module.entity_types),
        (t.ontology_relationship_types, module.relationship_types),
        (t.ontology_source_kinds, module.source_kinds),
        (t.ontology_properties, module.properties),
        (t.ontology_looks, module.looks),
        (t.ontology_known_pairs, module.known_pairs),
    ):
        if things:
            conn.execute(insert(table), _rows(module, things))
    if module.questions:
        asked = [{**asdict(q), "module": module.name} for q in module.questions]
        conn.execute(insert(t.ontology_questions), asked)
    if module.rules:
        conn.execute(
            insert(t.ontology_rules),
            [
                {
                    "name": rule.name,
                    "module": module.name,
                    "position": position,
                    "definition": rule.definition,
                    "says": rule.says,
                    "steps": rule.steps,
                    "levels": [asdict(level) for level in rule.levels],
                }
                for position, rule in enumerate(module.rules, 1)
            ],
        )
    if module.sha256 not in _texts_of(conn, module):
        conn.execute(
            insert(t.ontology_versions).values(
                module=module.name,
                version=module.version,
                sha256=module.sha256,
                document=document(module),
                loaded_by=by,
            )
        )


def _replace(conn: Connection, modules: Sequence[Module], by: str) -> None:
    """Put these modules in, in place of the versions there were. They are checked together, as
    the ontology they make with the others: a change that only holds as a whole, such as a core
    that drops what the platform's own types no longer use, goes in as a whole."""
    held = {m.name: m for m in stored(conn)}
    if by != BY_PLATFORM:
        for module in modules:
            _may_replace(conn, held.get(module.name), module)
    names = {m.name for m in modules}
    after = _ordered([*(m for m in held.values() if m.name not in names), *modules])
    _checked(conn, build(after))
    for module in _ordered(modules):
        _write(conn, module, by)
    forget()


def load(conn: Connection, module: Module, *, by: str) -> bool:
    """Put a module into the database, in place of the version there was; whether anything was
    written. The same text again writes nothing. A changed module carries a new version, and the
    ontology as a whole must still hold together and hold every type that a dataset states
    something of today: else it is refused, naming why, and nothing is written."""
    _alone(conn)
    before = by_name(stored(conn), module.name)
    if before is not None and before.sha256 == module.sha256:
        return False
    _replace(conn, [module], by)
    return True


def remove(conn: Connection, name: str) -> bool:
    """Take a module out of the database; whether it was there. Refused where the others do not
    hold together without it, or a dataset states something of one of its types today. The
    versions that were loaded stay kept. A shipped module comes back with the next fill."""
    from podcast_scraper.db import schema as t

    _alone(conn)
    held = stored(conn)
    if name not in {m.name for m in held}:
        return False
    _checked(conn, build([m for m in held if m.name != name]))
    conn.execute(delete(t.ontology_modules).where(t.ontology_modules.c.name == name))
    forget()
    return True


#: Who loaded what a fill loads. What anybody else loaded is theirs: a fill leaves it.
BY_PLATFORM = "the platform"


def owners(conn: Connection) -> dict[str, str]:
    """Who loaded each module the database holds."""
    from podcast_scraper.db.schema import ontology_modules as t

    return {name: by for name, by in conn.execute(select(t.c.name, t.c.loaded_by))}


def _lacking(conn: Connection, wanted: Sequence[Module]) -> list[Module]:
    """The seed's modules that the database does not hold, or holds as the platform loaded an
    earlier build's. One that a person loaded is theirs, whatever its version says: two texts
    may then claim one number, and a fill that tried to settle it would stop every write."""
    held, whose = {m.name: m for m in stored(conn)}, owners(conn)
    return [
        m
        for m in wanted
        if m.name not in held or (whose[m.name] == BY_PLATFORM and held[m.name].sha256 != m.sha256)
    ]


def kept(conn: Connection) -> list[str]:
    """The modules a person loaded that the seed writes differently: theirs are kept."""
    held, whose = {m.name: m for m in stored(conn)}, owners(conn)
    return sorted(
        m.name
        for m in seed()
        if m.name in held and whose[m.name] != BY_PLATFORM and held[m.name].sha256 != m.sha256
    )


def ensure(conn: Connection, *, by: str = BY_PLATFORM) -> list[str]:
    """Fill the database from the seed: the names of the modules that were loaded. One the
    database lacks is loaded; one the platform loaded from an earlier build is replaced by this
    build's. One that a person loaded is left as it is (:func:`kept`), and so is one the seed
    does not know."""
    wanted = seed()
    if not _lacking(conn, wanted):
        return []
    # Looked at again once nobody else writes: another process may have filled it meanwhile.
    _alone(conn)
    lacking = _lacking(conn, wanted)
    if lacking:
        _replace(conn, lacking, by)
    return [m.name for m in lacking]


def reset(conn: Connection, name: str) -> bool:
    """Give a module back to the build: the shipped one takes the place of a person's, and
    follows later builds again. Whether anything was written. Checked as any load is. Refused
    for a module the build does not ship."""
    from podcast_scraper.db.schema import ontology_modules as t

    shipped = by_name(seed(), name)
    if shipped is None:
        raise TypeRegistryError(f"this build ships no module {name!r}: nothing to go back to")
    _alone(conn)
    before = by_name(stored(conn), name)
    if before is not None and before.sha256 == shipped.sha256:
        if owners(conn)[name] == BY_PLATFORM:
            return False
        conn.execute(update(t).where(t.c.name == name).values(loaded_by=BY_PLATFORM))
        return True
    held = {m.name: m for m in stored(conn)}
    after = _ordered([*(m for m in held.values() if m.name != name), shipped])
    _checked(conn, build(after))
    _write(conn, shipped, BY_PLATFORM)
    forget()
    return True


def for_writing(conn: Connection) -> Registry:
    """The ontology a write is checked against: the database's, filled from the seed first where
    it lacks a module or holds an earlier version of one."""
    ensure(conn)
    return build(stored(conn))


def _installed() -> tuple[str, ...]:
    """The ontology files of the installed extensions, by their paths."""
    from podcast_scraper.extensions import load_extensions

    return tuple(str(path) for e in load_extensions() for path in getattr(e, "ontology", ()))


def forget() -> None:
    """Read the ontology again at the next question: after a load, and between tests."""
    global _kept, _fault
    _kept, _fault = None, None


@contextmanager
def within(registry: Registry) -> Iterator[Registry]:
    """Name the ontology for everything called inside: a write has checked against this one, in
    a transaction no other connection sees yet, and what it calls must read the same."""
    token = _named.set(registry)
    try:
        yield registry
    finally:
        _named.reset(token)


def _from_database() -> Optional[Registry]:
    """The ontology the database holds, read on one snapshot; nothing for a process with no
    database, or a database that holds no module yet. A fault is raised."""
    from podcast_scraper.db import engines

    for opened in (engines.corpus_ro_engine, engines.pipeline_rw_engine):
        try:
            engine = opened()
        except engines.DatabaseNotConfigured:
            continue
        with engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
            with conn.begin():
                modules = stored(conn)
        return build(modules) if modules else None
    return None


def _from_files() -> tuple[Registry, Optional[str]]:
    """The ontology as the files of this installation give it, for a reader that has no
    database to ask, and what had to be left out. A module's file that cannot be read, or that
    does not hold together with the others, is left out and said aloud: the platform's own types
    and the other modules' are read all the same. (A fill takes :func:`seed`, which refuses.)"""
    modules, faults = shipped(), []
    from podcast_scraper.extensions import load_extensions

    for extension in sorted(load_extensions(), key=lambda e: e.name):
        for path in getattr(extension, "ontology", ()):
            try:
                one = read(Path(path))
                build([*modules, one])
            except Exception as exc:  # noqa: BLE001 - one module's fault is not the others'
                why = (str(exc) or type(exc).__name__).splitlines()[0]
                faults.append(f"{extension.name}'s ontology file is left out ({why})")
                continue
            modules.append(one)
    return build(modules), "; ".join(faults) or None


def fault() -> Optional[str]:
    """What the last read of the ontology could not do: the database was there and could not be
    read, or a module's file was left out. Nothing when what is kept is whole."""
    return _fault


def current() -> Registry:
    """The ontology this process reads: what the database holds. For a process with no database,
    or an installation that has loaded none yet, what it would be filled from. Read again every
    :data:`KEEP_SECONDS`, so that a module loaded by one process is seen by the others.

    A database that is there and cannot be read does not swap an installation's ontology for the
    shipped one: what it gave last is kept, and the fault is said aloud each time. What is kept
    is kept for :data:`KEEP_SECONDS` whatever went wrong, so that a fault is not asked for again
    with every question; :func:`fault` says what it was."""
    global _kept, _for_modules, _fault
    named = _named.get()
    if named is not None:
        return named
    now = time.monotonic()
    if _kept is not None and now - _kept[0] < KEEP_SECONDS:
        # What no database gave was built from the installed modules' files: it stands for
        # those modules only.
        if _kept[2] or _for_modules == _installed():
            return _kept[1]
    why: Optional[str] = None
    try:
        found = _from_database()
    except Exception as exc:  # noqa: BLE001 - a reader goes on with what it has
        why = "the ontology was not read from the database ({})".format(
            (str(exc) or type(exc).__name__).splitlines()[0]
        )
        logger.warning("ontology: %s", why)
        if _kept is not None and _kept[2]:
            _kept, _fault = (now, _kept[1], True), why
            return _kept[1]
        found = None
    if found is None:
        found_in_files, left_out = _from_files()
        if left_out:
            logger.error("ontology: %s", left_out)
        why = "; ".join(w for w in (why, left_out) if w) or None
        _kept = (now, found_in_files, False)
    else:
        _kept = (now, found, True)
    _for_modules, _fault = _installed(), why
    return _kept[1]
