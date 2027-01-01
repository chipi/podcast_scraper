"""Reference lists the platform reads, as data in the database.

A reference list is a named document that code reads and that is no part of the ontology or of
any one source: the countries with the names publishers write them by, the outlines of countries,
the answers a vertical is expected to give. Each is kept in the database
(``knowledge_reference``), which is what the platform reads, with every loaded version. The files
this package ships are the seed an installation is filled from; a person loads a version of their
own by command, and what a person loaded is theirs: a fill never replaces it.

Only the lists of :func:`lists` exist: the platform's own, and those the installed modules bring.
Code reads each by its name, and each has a form that is checked when it is loaded.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import yaml
from sqlalchemy import delete, insert, select, update
from sqlalchemy.engine import Connection

logger = logging.getLogger(__name__)

COUNTRIES, OUTLINES = "countries", "country-outlines"
PLATFORM = "the platform"
_VERSION = re.compile(r"\d+(\.\d+)*")


class ReferenceError_(ValueError):
    """A reference list is not usable, and why."""


def _name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _words(value: Any) -> bool:
    return isinstance(value, dict) and all(_name(k) and _name(v) for k, v in value.items())


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _countries(doc: Mapping[str, Any]) -> Optional[str]:
    names = doc.get("names")
    if not _words(names) or not names:
        return "`names` is a table of code and name"
    also = doc.get("also") or {}
    if not isinstance(also, dict) or not all(
        isinstance(v, list) and v and all(_name(n) for n in v) for v in also.values()
    ):
        return "`also` is a table of code and a list of names, none of them empty"
    if set(also) - set(names):
        return f"`also` names codes that `names` lacks: {sorted(set(also) - set(names))}"
    never = doc.get("not_in_texts") or []
    if not isinstance(never, list) or not all(_name(n) for n in never):
        return "`not_in_texts` is a list of names"
    other = doc.get("other_places") or {}
    if not isinstance(other, dict) or not all(
        _name(k) and (v is None or isinstance(v, str)) for k, v in other.items()
    ):
        return "`other_places` is a table of a place and the code of the country it is in, or none"
    unknown = sorted({v for v in other.values() if v} - set(names))
    if unknown:
        return f"`other_places` names codes that `names` lacks: {unknown}"
    # One way of writing is one country: else which one a text names would be left to chance.
    written: dict[str, str] = {}
    for code, name in names.items():
        for way in (name, *also.get(code, ())):
            if way not in never and written.setdefault(way, code) != code:
                return f"{way!r} is written for two countries: {written[way]} and {code}"
    return None


def _ring(ring: Any) -> bool:
    return (
        isinstance(ring, list)
        and len(ring) >= 3
        and all(
            isinstance(p, list) and len(p) == 2 and _number(p[0]) and _number(p[1]) for p in ring
        )
    )


def _outlines(doc: Mapping[str, Any]) -> Optional[str]:
    held = doc.get("outlines")
    if not isinstance(held, dict) or not held:
        return "`outlines` is a table of code and polygons"
    for code, polygons in held.items():
        if not isinstance(polygons, list) or not all(
            isinstance(p, list) and p and all(_ring(r) for r in p) for p in polygons
        ):
            return (
                f"the outline of {code} is not a list of polygons, each a list of rings of at "
                "least three [longitude, latitude]"
            )
    part_of = doc.get("part_of") or {}
    if not _words(part_of) or set(part_of) - set(held):
        return "`part_of` is a table of an outlined area's code and the country it is part of"
    also_of = doc.get("also_of") or []
    if not isinstance(also_of, list):
        return "`also_of` is a list"
    for row in also_of:
        box = row[2] if isinstance(row, list) and len(row) == 3 else None
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(_number(n) for n in box)
            or not _name(row[0])
            or row[1] not in held
        ):
            return "`also_of` is a list of [code, outlined code, [west, south, east, north]]"
    return None


def _expected(doc: Mapping[str, Any]) -> Optional[str]:
    from podcast_scraper import knowledge_expect

    rows = doc.get("expected")
    if not isinstance(rows, list) or not all(isinstance(r, dict) and r.get("ask") for r in rows):
        return "`expected` is a list of rows, each with what it asks"
    unknown = sorted({str(r["ask"]) for r in rows} - set(knowledge_expect.ASKS))
    return f"nothing answers what these rows ask: {', '.join(unknown)}" if unknown else None


@dataclass(frozen=True)
class Kind:
    """One reference list the code reads: where its seed is, and what form it must have."""

    name: str
    #: Where the list is shipped: a path inside this package, or a file a module names.
    file: Any
    about: str
    check: Callable[[Mapping[str, Any]], Optional[str]]


#: The forms a list may have, by name, each with its check. A module brings a list of one of them.
FORMS: dict[str, tuple[str, Callable[[Mapping[str, Any]], Optional[str]]]] = {
    "countries": (
        "Countries by their ISO 3166 code, with the names publishers write them by.",
        _countries,
    ),
    "outlines": (
        "Outlines of countries, for drawing a map and telling where a point is.",
        _outlines,
    ),
    "expected": ("What a vertical is expected to answer once its sources are loaded.", _expected),
}

#: The lists the platform itself ships: those no vertical owns.
_CORE: tuple[Kind, ...] = (
    Kind(COUNTRIES, "data/countries.json", FORMS["countries"][0], FORMS["countries"][1]),
    Kind(OUTLINES, "data/country_outlines.json", FORMS["outlines"][0], FORMS["outlines"][1]),
)


def lists() -> dict[str, Kind]:
    """Every list there is, by name: the platform's own, and those the installed modules bring,
    each of a form the platform knows how to check."""
    from podcast_scraper.extensions import load_extensions

    found = {k.name: k for k in _CORE}
    for extension in sorted(load_extensions(), key=lambda e: e.name):
        for name, (form, path) in dict(getattr(extension, "reference_lists", {})).items():
            if form not in FORMS or name in found:
                raise ReferenceError_(
                    f"the module {extension.name!r} brings a list {name!r} of an unknown form "
                    f"{form!r}, or of a name that is taken"
                )
            found[name] = Kind(name, Path(path), FORMS[form][0], FORMS[form][1])
    return found


def of_form(form: str) -> list[str]:
    """The names of the lists of this form, in their order."""
    return sorted(n for n, k in lists().items() if k.check is FORMS[form][1])


@dataclass(frozen=True)
class Document:
    """A reference list as it is written."""

    name: str
    version: str
    document: Mapping[str, Any]
    sha256: str


def made(name: str, doc: Any, source: str = "") -> Document:
    """The list ``name`` of this content; refused where it is not one the code reads, names no
    version, or does not have the list's form."""
    where = source or f"the list {name}"
    known = lists()
    kind = known.get(name)
    if kind is None:
        raise ReferenceError_(f"no list is named {name!r}: there are {', '.join(sorted(known))}")
    if not isinstance(doc, dict):
        raise ReferenceError_(f"{where} is not a table of keys and values")
    version = doc.get("version")
    if isinstance(version, int) and not isinstance(version, bool):
        version = str(version)
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ReferenceError_(
            f"{where}: version {version!r} is not whole numbers with dots between, in quotes"
        )
    try:
        wrong = kind.check(doc)
        said = json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        # A value of a form the list does not have, such as a date that a YAML file leaves bare.
        raise ReferenceError_(f"{where} does not have the list's form: {exc}") from exc
    if wrong:
        raise ReferenceError_(f"{where}: {wrong}")
    return Document(name, version, doc, hashlib.sha256(said.encode("utf-8")).hexdigest())


def read(name: str, path: Path) -> Document:
    """The list ``name`` from a file, JSON or YAML."""
    try:
        text = path.read_text("utf-8")
        doc = yaml.safe_load(text) if path.suffix in (".yaml", ".yml") else json.loads(text)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ReferenceError_(f"{path}: {exc}") from exc
    return made(name, doc, path.name)


#: By the list's name and its file: another set of extensions may bring the name with another file.
_seeded: dict[tuple[str, str], Document] = {}


def shipped(name: str) -> Document:
    """The list as this package ships it: what an installation is filled from."""
    kind = lists()[name]
    key = (name, str(kind.file))
    if key not in _seeded:
        if isinstance(kind.file, Path):
            text, said = kind.file.read_text("utf-8"), kind.file.name
        else:
            text = resources.files("podcast_scraper").joinpath(kind.file).read_text("utf-8")
            said = str(kind.file)
        doc = yaml.safe_load(text) if said.endswith((".yaml", ".yml")) else json.loads(text)
        _seeded[key] = made(name, doc, said)
    return _seeded[key]


# --- In the database: what the platform reads. ---

#: How long a process keeps a list it read before it looks whether it changed.
KEEP_SECONDS = 30.0
#: By name: when it was looked at, the list, and whether the database gave it.
_kept: dict[str, tuple[float, Document, bool]] = {}


def held(conn: Connection) -> dict[str, tuple[str, str, str]]:
    """``name -> (version, sha256, loaded by)`` of every list the database holds."""
    from podcast_scraper.db.schema import knowledge_reference as t

    rows = conn.execute(select(t.c.name, t.c.version, t.c.sha256, t.c.loaded_by))
    return {name: (version, sha, by) for name, version, sha, by in rows}


def stored(conn: Connection, name: str) -> Optional[Document]:
    """The list the database holds under this name, or None."""
    from podcast_scraper.db.schema import knowledge_reference as t

    row = conn.execute(
        select(t.c.version, t.c.document, t.c.sha256).where(t.c.name == name)
    ).first()
    return Document(name, row[0], row[1], row[2]) if row is not None else None


def _alone(conn: Connection) -> None:
    from podcast_scraper.db import knowledge_store

    knowledge_store.lock_writes(conn)


def _texts_of(conn: Connection, doc: Document) -> list[str]:
    """The sha of every content that was loaded under this list's name and version."""
    from podcast_scraper.db.schema import knowledge_reference_versions as versions

    kept = select(versions.c.sha256).where(
        versions.c.name == doc.name, versions.c.version == doc.version
    )
    return list(conn.execute(kept).scalars())


def _write(conn: Connection, doc: Document, by: str) -> None:
    from podcast_scraper.db import schema as t

    ref, versions = t.knowledge_reference, t.knowledge_reference_versions
    conn.execute(delete(ref).where(ref.c.name == doc.name))
    conn.execute(
        insert(ref).values(
            name=doc.name,
            version=doc.version,
            sha256=doc.sha256,
            document=doc.document,
            loaded_by=by,
        )
    )
    if doc.sha256 not in _texts_of(conn, doc):
        conn.execute(
            insert(versions).values(
                name=doc.name,
                version=doc.version,
                sha256=doc.sha256,
                document=doc.document,
                loaded_by=by,
            )
        )


def load(conn: Connection, doc: Document, *, by: str) -> bool:
    """Put a list into the database, whole, in place of the one there was; whether anything was
    written. The same content again writes nothing. A person's changed list carries a new
    version; every content is kept, with who loaded it. What ``by`` loads is theirs: a fill
    leaves it."""
    _alone(conn)
    before = held(conn).get(doc.name)
    if before is not None and before[1] == doc.sha256:
        return False
    # A person picks another number for another content. The build's own fill is never refused
    # for a number: a person's content and a later build's may have claimed the same one.
    others = [sha for sha in _texts_of(conn, doc) if sha != doc.sha256]
    if by != PLATFORM and ((before is not None and before[0] == doc.version) or others):
        raise ReferenceError_(
            f"the list {doc.name!r} is changed and still says version {doc.version}: a changed "
            "list carries a new version"
        )
    _write(conn, doc, by)
    forget()
    return True


def _lacking(conn: Connection) -> list[Document]:
    """The shipped lists the database does not hold, or holds as the platform loaded an earlier
    build's. One that a person loaded is theirs."""
    have = held(conn)
    return [
        shipped(name)
        for name in lists()
        if name not in have or (have[name][2] == PLATFORM and have[name][1] != shipped(name).sha256)
    ]


def kept(conn: Connection) -> list[str]:
    """The lists a person loaded that this build ships differently: theirs are kept."""
    have = held(conn)
    return sorted(
        n
        for n, (_v, sha, by) in have.items()
        if n in lists() and by != PLATFORM and sha != shipped(n).sha256
    )


def ensure(conn: Connection) -> list[str]:
    """Fill the database from the shipped lists: the names of those that were loaded."""
    if not _lacking(conn):
        return []
    _alone(conn)
    return [doc.name for doc in _lacking(conn) if load(conn, doc, by=PLATFORM)]


def reset(conn: Connection, name: str) -> bool:
    """Give a list back to the build: the shipped one takes the place of a person's, and follows
    later builds again. Whether anything was written."""
    from podcast_scraper.db.schema import knowledge_reference as t

    if name not in lists():
        raise ReferenceError_(f"no list is named {name!r}: there are {', '.join(sorted(lists()))}")
    _alone(conn)
    before, doc = held(conn).get(name), shipped(name)
    if before is not None and before[1] == doc.sha256:
        if before[2] == PLATFORM:
            return False
        conn.execute(update(t).where(t.c.name == name).values(loaded_by=PLATFORM))
        return True
    _write(conn, doc, PLATFORM)
    forget()
    return True


def forget() -> None:
    """Look at the lists again at the next question: after a load, and between tests."""
    _kept.clear()


def _from_database(name: str, have: Optional[Document]) -> Optional[Document]:
    """The list the database holds, fetched only where it is not the one this process has; None
    for a process with no database, or a database that does not hold it yet. A fault is raised."""
    from podcast_scraper.db import engines
    from podcast_scraper.db.schema import knowledge_reference as t

    for opened in (engines.corpus_ro_engine, engines.pipeline_rw_engine):
        try:
            engine = opened()
        except engines.DatabaseNotConfigured:
            continue
        with engines.read_connection(engine) as conn:
            sha = conn.execute(select(t.c.sha256).where(t.c.name == name)).scalar_one_or_none()
            if sha is None:
                return None
            if have is not None and have.sha256 == sha:
                return have
            return stored(conn, name)
    return None


def current(name: str) -> Document:
    """The list this process reads: what the database holds; for a process with no database, or
    an installation that has loaded none yet, what this package ships. A database that is there
    and cannot be read keeps the list it gave last, and says so."""
    now = time.monotonic()
    had = _kept.get(name)
    if had is not None and now - had[0] < KEEP_SECONDS:
        return had[1]
    try:
        found = _from_database(name, had[1] if had is not None and had[2] else None)
    except Exception as exc:  # noqa: BLE001 - a reader goes on with what it has
        why = (str(exc) or type(exc).__name__).splitlines()[0]
        logger.warning("reference list %s: not read from the database (%s)", name, why)
        if had is not None and had[2]:
            _kept[name] = (now, had[1], True)
            return had[1]
        found = None
    doc = found if found is not None else shipped(name)
    _kept[name] = (now, doc, found is not None)
    return doc
