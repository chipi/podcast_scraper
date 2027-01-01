"""Which published datasets the platform keeps: a list in the database, not in code.

The platform reads the table ``knowledge_sources`` (:func:`listed`). An empty installation is
filled (:func:`ensure`) from the sources its modules bring (``sources.yaml`` in each module's
package), the shipped list, and from a file of the deployment's own in the same form, named by
``PODCAST_KNOWLEDGE_SOURCES``::

    without: [capec]             # shipped ones you do without; `defaults: false` for all
    sources:
      - name: our-threats
        reader: stix             # or taxii, for a TAXII 2.1 collection
        url: https://intel.example.org/bundle.json
        title: Our own threat reports
        licence: Internal
        credit: Example Security Team
        headers: {Authorization: "Bearer ${OUR_INTEL_TOKEN}"}
        show: true               # you agree that it is shown

A person adds, changes, enables, disables and removes a source with ``podcast_scraper knowledge
sources``. What a person changed, a fill leaves as it is; every change is logged
(``knowledge_source_changes``). A key is named as ``${VARIABLE}`` and read from the environment:
it is never in the file and never in the database. A process with no database reads the two
files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.engine import Connection

from podcast_scraper.knowledge_data import DatasetSpec, Reader

ENV_SOURCES = "PODCAST_KNOWLEDGE_SOURCES"
_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
#: What a header that may carry a key holds: the name of a variable, after one word such as
#: ``Bearer`` at most. Nothing else, so that no key is written into a file or the database.
_BY_VARIABLE = re.compile(r"(?:[A-Za-z][A-Za-z0-9_-]*\s+)?\$\{[A-Za-z_][A-Za-z0-9_]*\}")
#: Headers that say how to answer and carry no key: these may hold plain words.
_PLAIN_HEADERS = frozenset(
    {"accept", "accept-encoding", "accept-language", "content-type", "user-agent"}
)
#: A part of an address that carries a key. A key goes into a header, by a variable.
_KEY_IN_URL = re.compile(
    r"(?i)[?&][^=&#]*(key|token|secret|passw|signature|auth)[^=&#]*=|://[^/@\s]*@"
)


class SourceError(ValueError):
    """The list of sources is not usable, and why."""


class Terms(BaseModel):
    """What the publisher allows, as somebody read it: the counterpart of a feed's rights."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    #: The page that says it.
    url: str = Field(pattern=r"^https?://\S+$")
    #: Its own words, not ours; empty when no page says it.
    says: str = Field(default="", max_length=600)
    checked_on: date
    #: ``unclear`` is an answer: it says that somebody looked.
    show: Literal["yes", "no", "unclear"]
    commercial: Literal["yes", "no", "unclear"]
    #: Whether text or data may be used to train a model.
    train: Literal["yes", "no", "unclear"] = "unclear"


class Source(BaseModel):
    """One row of the list."""

    # A refusal never repeats what was written: it might be a key.
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,99}$")
    reader: str = Field(min_length=1)
    url: str = Field(pattern=r"^https?://\S+$")
    title: str = Field(min_length=1, max_length=300)
    credit: str = Field(min_length=1, max_length=500)
    licence: str = Field(min_length=1, max_length=200)
    licence_url: str = ""
    landing_url: str = ""
    #: Whose dataset it is; ``local`` for one a deployment adds.
    provider: str = Field(default="local", pattern=r"^[a-z0-9][a-z0-9-]*$")
    #: The dataset's own name, when it is not the row's.
    dataset_id: str = ""
    terms: Optional[Terms] = None
    #: The ground on which it may assert relationships; without one it asserts none.
    authority: Literal["", "curator", "self_report", "own_records", "attestation"] = ""
    #: The relationship types it may assert; left out: all that its reader can state.
    asserts: Optional[list[str]] = None
    #: What it covers and what it is known to leave out, for the vertical's inventory.
    covers: str = Field(default="", max_length=400)
    lacks: str = Field(default="", max_length=400)
    refresh: bool = True
    #: ``keeps``: the file holds only the latest, and what drops out of it stays, for ``keep_days``
    #: when given. ``matters_days``: how long after its last sign an event is still shown first.
    keeps: bool = False
    keep_days: Optional[int] = Field(default=None, ge=1)
    matters_days: Optional[int] = Field(default=None, ge=1)
    show: bool = False
    headers: dict[str, str] = Field(default_factory=dict)
    #: Why it is here and what it is good for, for whoever reads the list.
    about: str = ""

    @field_validator("headers")
    @classmethod
    def _no_secret(cls, value: dict[str, str]) -> dict[str, str]:
        for name, said in value.items():
            if name.lower() not in _PLAIN_HEADERS and not _BY_VARIABLE.fullmatch(said.strip()):
                raise ValueError(
                    f"header {name}: a key is named as ${{VARIABLE}}, after one word such as "
                    "Bearer at most, and never written out"
                )
        return value

    @field_validator("url", "landing_url", "licence_url")
    @classmethod
    def _no_key_in_address(cls, value: str) -> str:
        if _KEY_IN_URL.search(value):
            raise ValueError("an address carries no key: send it in a header, as ${VARIABLE}")
        return value

    @model_validator(mode="after")
    def _kept_for(self) -> "Source":
        if self.keep_days is not None and not self.keeps:
            raise ValueError("keep_days is for a source with keeps: true")
        return self

    @property
    def terms_note(self) -> str:
        """What to know of its terms before using it; empty when they allow showing and commercial
        use. A note, not a gate: the platform loads and shows every source that is agreed to."""
        if self.terms is None:
            return "nobody wrote down its terms"
        notes = []
        if self.terms.show != "yes":
            notes.append(f"whether its terms allow showing it is {self.terms.show}")
        if self.terms.commercial != "yes":
            said = "not allowed" if self.terms.commercial == "no" else "unclear"
            notes.append(f"commercial use is {said}")
        return "; ".join(notes)

    def spec(self) -> DatasetSpec:
        """The dataset this row stands for, with its keys read from the environment. A key whose
        variable is not set does not make the list unreadable: the dataset says what it misses
        and is refused when it is fetched."""
        headers, missing = {}, ""
        try:
            headers = {k: _filled(self.name, v) for k, v in self.headers.items()}
        except SourceError as exc:
            missing = str(exc)
        return DatasetSpec(
            provider=self.provider,
            dataset_id=self.dataset_id or self.name,
            title=self.title,
            url=self.url,
            landing_url=self.landing_url or self.url,
            licence=self.licence,
            licence_url=self.licence_url,
            credit_text=self.credit,
            refresh=self.refresh,
            keeps=self.keeps,
            keep_days=self.keep_days,
            matters_days=self.matters_days,
            headers=headers,
            missing=missing,
            reader=self.reader,
            show=self.show,
            terms_note=self.terms_note,
            authority=self.authority,
            asserts=None if self.asserts is None else frozenset(self.asserts),
        )


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    defaults: bool = True
    #: Not ``off``: YAML reads that word as false.
    without: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


def _filled(name: str, text: str) -> str:
    def value(match: re.Match[str]) -> str:
        found = os.environ.get(match.group(1), "")
        if not found:
            raise SourceError(f"source {name!r} needs {match.group(1)}, which is not set")
        return found

    return _VARIABLE.sub(value, text)


def _read(path: Path) -> _File:
    try:
        return _File.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SourceError(f"{path}: {exc}") from exc


SHIPPED_FROM, FILE, PERSON = "shipped", "file", "person"
#: Who wrote a row that a fill wrote.
PLATFORM, DEPLOYMENT = "the platform", "the deployment's file"


@dataclass(frozen=True)
class Seed:
    """What an installation is filled from: the shipped list, then the deployment's own file."""

    #: Each source with where it comes from (``shipped`` or ``file``), in the order written.
    sources: tuple[tuple[Source, str], ...]
    #: The shipped sources the deployment's file does without.
    without: frozenset[str]
    #: A file of the deployment is named: the seed speaks for its sources too.
    file: bool = False

    def listed(self) -> list[Source]:
        """The sources a process with no database reads."""
        return [s for s, _ in self.sources if s.name not in self.without]


def shipped() -> list[Source]:
    """The sources the installed modules bring, module by module in the order they are loaded,
    and within a module in the order its file lists them. The platform itself ships none: a
    source belongs to the vertical whose reader reads it."""
    from podcast_scraper.extensions import load_extensions

    found: list[Source] = []
    for extension in load_extensions():
        for path in getattr(extension, "sources", ()):
            found += _read(Path(path)).sources
    names = [s.name for s in found]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise SourceError(f"a source is shipped twice: {', '.join(twice)}")
    return found


def seed(path: Optional[Path] = None) -> Seed:
    """The shipped list and, after it, the deployment's own file; refused where one does not
    read, names a shipped source that is not there, or the two name a source or a dataset twice."""
    named = os.environ.get(ENV_SOURCES, "").strip()
    chosen = path or (Path(named) if named else None)
    defaults = shipped()
    if chosen is None:
        return Seed(tuple((s, SHIPPED_FROM) for s in defaults), frozenset())
    own = _read(chosen)
    unknown = sorted(set(own.without) - {s.name for s in defaults})
    if unknown:
        raise SourceError(f"{chosen}: no default source is named {', '.join(unknown)}")
    without = {s.name for s in defaults} if not own.defaults else set(own.without)
    kept = [s for s in defaults if s.name not in without]
    out = [*kept, *own.sources]
    names, places = [s.name for s in out], [(s.provider, s.dataset_id or s.name) for s in out]
    twice = {str(x) for x in (*names, *places) if (*names, *places).count(x) > 1}
    if twice:
        raise SourceError(f"{chosen}: named twice: {', '.join(sorted(twice))}")
    both = sorted({s.name for s in own.sources} & without)
    if both:
        raise SourceError(f"{chosen}: done without and written again: {', '.join(both)}")
    return Seed(
        (*((s, SHIPPED_FROM) for s in defaults), *((s, FILE) for s in own.sources)),
        frozenset(without),
        True,
    )


def _from_database() -> Optional[list[Source]]:
    """The enabled sources the database holds, in their order; nothing for a process with no
    database, or a database whose list was not filled yet. A fault is raised."""
    from podcast_scraper.db import engines

    for opened in (engines.corpus_ro_engine, engines.pipeline_rw_engine):
        try:
            engine = opened()
        except engines.DatabaseNotConfigured:
            continue
        with engines.read_connection(engine) as conn:
            held = stored(conn)
        return [h.source for h in held if h.enabled] if held else None
    return None


def listed(path: Optional[Path] = None) -> list[Source]:
    """The sources of this installation, in their order: one that refers to another's entities
    comes after it. They are read from the database; a process with no database, or an
    installation whose list was not filled yet, reads what it would be filled from. ``path``
    names a file to read in place of the deployment's own, and then the database is not asked."""
    if path is None:
        try:
            found = _from_database()
        except SourceError:
            raise
        except Exception as exc:  # noqa: BLE001 - said in a sentence, and nothing is loaded on it
            why = str(exc).splitlines()[0]
            raise SourceError(f"the list of sources was not read from the database: {why}") from exc
        if found is not None:
            return found
    return seed(path).listed()


def datasets(readers: dict[str, Reader]) -> dict[str, tuple[Reader, DatasetSpec]]:
    """``name -> (reader, dataset)`` of every listed source."""
    out: dict[str, tuple[Reader, DatasetSpec]] = {}
    for source in listed():
        reader = readers.get(source.reader)
        if reader is None:
            raise SourceError(
                f"source {source.name!r}: no reader {source.reader!r}; there are "
                f"{', '.join(sorted(readers))}"
            )
        unknown = sorted(set(source.asserts or ()) - set(_relationship_types()))
        if unknown:
            raise SourceError(
                f"source {source.name!r} may assert only declared relationship types, not "
                f"{', '.join(unknown)}"
            )
        out[source.name] = (reader, source.spec())
    return out


def _relationship_types() -> set[str]:
    from podcast_scraper.knowledge_types import registry

    return set(registry().relationship_types)


def describe(sources: Optional[list[Source]] = None) -> list[dict[str, Any]]:
    """The list as plain values, without what a private source's request carries."""
    return [s.model_dump(mode="json", exclude={"headers"}) for s in (sources or listed())]


# --- In the database: what the platform reads. ---


@dataclass(frozen=True)
class Held:
    """One source as the database holds it."""

    source: Source
    position: int
    enabled: bool
    #: Where it comes from: the shipped list, the deployment's file, or a person.
    came_from: str
    #: A person changed it: a fill leaves it as it is.
    own: bool
    #: Who said whether it is enabled: ``seed``, ``file`` or ``person``.
    enabled_by: str
    seed_sha: str
    changed_by: str

    @property
    def persons(self) -> bool:
        """Its content is a person's word."""
        return self.own or self.came_from == PERSON


_FIELDS = tuple(Source.model_fields)


def _plain(source: Source) -> dict[str, Any]:
    """The source as plain values: what is stored, logged and compared. A header that may carry
    a key holds the name of a variable and nothing else (the model refuses anything more)."""
    return source.model_dump(mode="json")


def _sha(source: Source) -> str:
    return hashlib.sha256(json.dumps(_plain(source), sort_keys=True).encode("utf-8")).hexdigest()


def _dataset(source: Source) -> tuple[str, str]:
    """The dataset a source stands for."""
    return source.provider, source.dataset_id or source.name


def stored(conn: Connection) -> list[Held]:
    """Every source the database holds, enabled or not, in the order they are read in."""
    from podcast_scraper.db.schema import knowledge_sources as t

    out = []
    for row in conn.execute(select(t).order_by(t.c.position, t.c.name)).mappings():
        try:
            source = Source.model_validate({name: row[name] for name in _FIELDS})
        except ValueError as exc:
            raise SourceError(
                f"source {row['name']!r} in the database does not read: {exc}"
            ) from exc
        out.append(
            Held(
                source,
                row["position"],
                row["enabled"],
                row["came_from"],
                row["own"],
                row["enabled_by"],
                row["seed_sha"],
                row["changed_by"],
            )
        )
    return out


def _alone(conn: Connection) -> None:
    """Hold the other writers of reference knowledge off until this transaction ends."""
    from podcast_scraper.db import knowledge_store

    knowledge_store.lock_writes(conn)


@dataclass(frozen=True)
class Plan:
    """The list as a fill leaves it, worked out before anything is written."""

    rows: Mapping[str, Held]
    #: A person's sources that the seed now writes differently: theirs are kept.
    kept: tuple[str, ...]
    #: Seed sources left disabled because a person's source stands for the same dataset.
    clash: tuple[str, ...]


def planned(held: Mapping[str, Held], wanted: Seed) -> Plan:
    """What a fill makes of the list. The seed speaks for its own rows and for nothing else:

    - a source it names and the list lacks is added; one it wrote and now writes differently is
      changed; each stands where the seed lists it;
    - one that came from it and that it no longer names is disabled, and a shipped one the
      deployment's file does without is disabled;
    - what a person wrote or changed keeps its content and whether it is enabled; what a person
      enabled or disabled stays so;
    - where no file is named, nothing here speaks for the file: its sources, and what it did
      without, stay as they are;
    - a seed source that stands for a dataset which a person's enabled source stands for is left
      disabled, and said.
    """
    rows: dict[str, Held] = {}
    kept, clash = [], []
    theirs = {_dataset(h.source): n for n, h in held.items() if h.persons and h.enabled}
    for position, (source, came_from) in enumerate(wanted.sources, 1):
        name, before = source.name, held.get(source.name)
        if before is not None and before.persons:
            if _plain(before.source) != _plain(source):
                kept.append(name)
            rows[name] = replace(before, position=position)
            continue
        clashes = theirs.get(_dataset(source), name) != name
        if clashes:
            clash.append(name)
        without = name in wanted.without
        if before is not None and before.enabled_by == PERSON:
            enabled, enabled_by = before.enabled and not clashes, PERSON
        elif before is not None and before.enabled_by == "file" and not wanted.file:
            enabled, enabled_by = before.enabled and not clashes, "file"
        else:
            enabled, enabled_by = not without and not clashes, "file" if without else "seed"
        same = before is not None and before.seed_sha == _sha(source)
        by = PLATFORM if came_from == SHIPPED_FROM else DEPLOYMENT
        rows[name] = Held(
            source,
            position,
            enabled,
            came_from,
            False,
            enabled_by,
            _sha(source),
            before.changed_by if before is not None and same else by,
        )
    rest = sorted((h for n, h in held.items() if n not in rows), key=lambda h: h.position)
    for position, h in enumerate(rest, len(wanted.sources) + 1):
        stays = h.persons or h.enabled_by == PERSON or (h.came_from == FILE and not wanted.file)
        rows[h.source.name] = (
            replace(h, position=position)
            if stays
            else replace(h, position=position, enabled=False, enabled_by="seed")
        )
    return Plan(rows, tuple(sorted(kept)), tuple(sorted(clash)))


def _code() -> tuple[set[str], set[str]]:
    """The readers this build has, and the datasets a module declares by itself."""
    from podcast_scraper.extensions import load_extensions

    readers: set[str] = set()
    declared: set[str] = set()
    for extension in load_extensions():
        for kind, reader in extension.dataset_readers.items():
            readers.add(kind)
            declared |= set(reader.datasets)
    return readers, declared


def _relationship_types_of(conn: Connection) -> set[str]:
    """The relationship types of the ontology this database holds, or would be filled with."""
    from podcast_scraper import ontology
    from podcast_scraper.knowledge_types import build

    held = ontology.stored(conn)
    return set(build(held if held else ontology.seed()).relationship_types)


def _fits(
    conn: Connection, rows: Mapping[str, Held], written: Sequence[str], *, a_persons: bool
) -> None:
    """Refuse a list in which two enabled sources stand for one dataset, and a written source
    that may assert a relationship type the ontology does not hold. A person's is also refused
    for a reader this build does not have, or a name a module declares: a slip would make the
    whole list unreadable."""
    taken: dict[tuple[str, str], str] = {}
    for name, row in rows.items():
        if not row.enabled:
            continue
        other = taken.setdefault(_dataset(row.source), name)
        if other != name:
            provider, dataset = _dataset(row.source)
            raise SourceError(
                f"source {name!r} stands for {provider}/{dataset}, as {other!r} does: "
                "disable one of them"
            )
    known = _relationship_types_of(conn)
    readers, declared = _code() if a_persons else (set(), set())
    for name in written:
        source = rows[name].source
        unknown = sorted(set(source.asserts or ()) - known)
        if unknown:
            raise SourceError(
                f"source {name!r} may assert only declared relationship types, not "
                f"{', '.join(unknown)}"
            )
        if a_persons and source.reader not in readers:
            raise SourceError(
                f"source {name!r}: no reader {source.reader!r}; there are "
                f"{', '.join(sorted(readers))}"
            )
        if a_persons and name in declared:
            raise SourceError(f"source {name!r}: a module declares a dataset of this name")


def _log(
    conn: Connection,
    name: str,
    what: str,
    before: Optional[dict[str, Any]],
    after: Optional[dict[str, Any]],
    by: str,
) -> None:
    from podcast_scraper.db.schema import knowledge_source_changes as log

    conn.execute(
        insert(log).values(name=name, what=what, before=before, after=after, changed_by=by)
    )


def _values(row: Held) -> dict[str, Any]:
    return {
        **_plain(row.source),
        "dataset": row.source.dataset_id or row.source.name,
        "position": row.position,
        "came_from": row.came_from,
        "own": row.own,
        "seed_sha": row.seed_sha,
    }


def _apply(
    conn: Connection,
    before: Mapping[str, Held],
    after: Mapping[str, Held],
    by: Callable[[Held], str],
) -> dict[str, list[str]]:
    """Make the list ``after`` of ``before``, and log each change with who made it. A source is
    turned off before its dataset changes and on again at the end, so that no two enabled
    sources stand for one dataset at any moment."""
    from podcast_scraper.db.schema import knowledge_sources as t

    said: dict[str, list[str]] = {
        k: [] for k in ("added", "changed", "disabled", "enabled", "removed")
    }
    for name, old in before.items():
        new = after.get(name)
        if new is None:
            conn.execute(delete(t).where(t.c.name == name))
            _log(conn, name, "removed", _plain(old.source), None, by(old))
            said["removed"].append(name)
        elif old.enabled and (not new.enabled or _dataset(old.source) != _dataset(new.source)):
            conn.execute(update(t).where(t.c.name == name).values(enabled=False))
    for name, new in after.items():
        was, who = before.get(name), by(new)
        if was is None:
            conn.execute(
                insert(t).values(
                    **_values(new), enabled=False, enabled_by=new.enabled_by, changed_by=who
                )
            )
            _log(conn, name, "added", None, _plain(new.source), who)
            said["added"].append(name)
        elif _values(was) != _values(new):
            wrote = _plain(was.source) != _plain(new.source)
            extra = {"changed_by": who, "changed_at": func.now()} if wrote else {}
            conn.execute(update(t).where(t.c.name == name).values(**_values(new), **extra))
            if wrote:
                _log(conn, name, "changed", _plain(was.source), _plain(new.source), who)
                said["changed"].append(name)
    for name, new in after.items():
        was, who = before.get(name), by(new)
        word = "enabled" if new.enabled else "disabled"
        if was is None:
            if not new.enabled:
                _log(conn, name, word, None, None, who)
                said[word].append(name)
            else:
                conn.execute(update(t).where(t.c.name == name).values(enabled=True))
            continue
        flips, hands = was.enabled != new.enabled, was.enabled_by != new.enabled_by
        conn.execute(
            update(t)
            .where(t.c.name == name)
            .values(
                enabled=new.enabled,
                enabled_by=new.enabled_by,
                **({"changed_by": who, "changed_at": func.now()} if flips or hands else {}),
            )
        )
        if flips or hands:
            # Also when only whose word it is changes: a person who enables what is enabled
            # keeps it so against a later fill, and that is a change to the list.
            _log(conn, name, word, None, None, who)
        if flips:
            said[word].append(name)
    return {k: sorted(v) for k, v in said.items()}


def ensure(conn: Connection, path: Optional[Path] = None) -> dict[str, list[str]]:
    """Fill the list from the seed (:func:`planned`): what was ``added``, ``changed``,
    ``disabled`` and ``enabled``, what was ``kept`` because a person changed it, and what was
    left disabled for a ``clash`` with a person's source."""
    wanted = seed(path)
    _alone(conn)
    before = {h.source.name: h for h in stored(conn)}
    plan = planned(before, wanted)
    written = [
        n
        for n, new in plan.rows.items()
        if n not in before or _plain(before[n].source) != _plain(new.source)
    ]
    _fits(conn, plan.rows, written, a_persons=False)

    def by(row: Held) -> str:
        return DEPLOYMENT if row.came_from == FILE or row.enabled_by == "file" else PLATFORM

    said = _apply(conn, before, plan.rows, by)
    return {**said, "kept": list(plan.kept), "clash": list(plan.clash)}


def put(conn: Connection, source: Source, *, by: str) -> str:
    """A person adds a source, or changes one: ``added``, ``changed``, or ``unchanged`` where
    it says what the list says already. A changed or added source is theirs from then on: a fill
    leaves it as it is. Whether it is enabled is not touched: a new one is."""
    _alone(conn)
    before = {h.source.name: h for h in stored(conn)}
    old = before.get(source.name)
    if old is not None and _plain(old.source) == _plain(source):
        return "unchanged"
    last = max((h.position for h in before.values()), default=0)
    new = (
        replace(old, source=source, own=True, seed_sha="")
        if old is not None
        else Held(source, last + 1, True, PERSON, True, PERSON, "", by)
    )
    after = {**before, source.name: new}
    _fits(conn, after, [source.name], a_persons=True)
    _apply(conn, before, after, lambda _row: by)
    return "added" if old is None else "changed"


def enable(conn: Connection, name: str, enabled: bool, *, by: str) -> bool:
    """A person enables or disables a source; whether that changed anything. It stays so: a
    fill does not set it again. What was loaded from a disabled source stays loaded. Unknown:
    :class:`SourceError`."""
    _alone(conn)
    before = {h.source.name: h for h in stored(conn)}
    if name not in before:
        raise SourceError(f"no source is named {name!r}")
    old = before[name]
    if old.enabled == enabled and old.enabled_by == PERSON:
        return False
    after = {**before, name: replace(old, enabled=enabled, enabled_by=PERSON)}
    _fits(conn, after, [], a_persons=True)
    _apply(conn, before, after, lambda _row: by)
    return True


def remove(conn: Connection, name: str, *, by: str) -> bool:
    """A person takes a source out; whether it was there. One that the shipped list or the
    deployment's file names would come back with the next fill: removing it is refused, saying
    to disable it. What was loaded from it stays loaded."""
    _alone(conn)
    before = {h.source.name: h for h in stored(conn)}
    if name not in before:
        return False
    if name in {s.name for s, _ in seed().sources}:
        raise SourceError(
            f"source {name!r} is on the shipped list or in the deployment's file and would "
            "come back with the next fill: disable it instead"
        )
    _apply(conn, before, {n: h for n, h in before.items() if n != name}, lambda _row: by)
    return True


def reset(conn: Connection, name: str, *, by: str) -> dict[str, list[str]]:
    """A person gives a source back to the seed: its content and whether it is enabled follow
    the shipped list or the deployment's file again, from this moment. What the fill that follows
    did. Refused for a source the seed does not name: there is nothing to go back to."""
    from podcast_scraper.db.schema import knowledge_sources as t

    _alone(conn)
    before = {h.source.name: h for h in stored(conn)}
    if name not in before:
        raise SourceError(f"no source is named {name!r}")
    if name not in {s.name for s, _ in seed().sources}:
        raise SourceError(f"source {name!r} is on no list to go back to: it is a person's own")
    conn.execute(
        update(t)
        .where(t.c.name == name)
        .values(own=False, enabled_by="seed", seed_sha="", changed_by=by, changed_at=func.now())
    )
    return ensure(conn)


def read_file(path: Path) -> tuple[list[Source], list[str]]:
    """The sources a file of this form writes, and the shipped ones it does without: those it
    names, or every one where it says ``defaults: false``."""
    own = _read(path)
    without = list(own.without) if own.defaults else [s.name for s in shipped()]
    return list(own.sources), without
