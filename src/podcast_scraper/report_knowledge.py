"""Catalogues of published threat reports: who wrote what about which malware and which group.

Only what a catalogue says about a report is read here: its title, publisher, day and address, and
what it is on. Never its text or its file. The kinds are those of ``security_knowledge``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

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
from podcast_scraper.knowledge_types import EntityType, RelationshipType

name = "report"
#: The version of this module's types. Stored with every release.
version = "1"

#: Whose groups both catalogues use. Their ids are those of the source ``misp-actors``.
_GALAXY = "https://raw.githubusercontent.com/MISP/misp-galaxy/main/clusters/threat-actor.json"


def entity_types() -> Sequence[EntityType]:
    """None of its own."""
    return ()


def relationship_types() -> Sequence[RelationshipType]:
    """None of its own."""
    return ()


def address(url: str) -> str:
    """The address without what differs between two copies of one link."""
    return re.sub(r"^https?://(www\.)?", "", url.partition("#")[0]).rstrip("/")


def _report(
    key: str, scheme: str, title: str, url: str, day: str, by: str, language: str, pdf: str = ""
) -> Entity:
    props = {"url": url, "published": day, "publisher": by, "language": language, "file": pdf}
    where = address(url)
    # One report in two catalogues has one address, and that is what joins them.
    numbers = (("url", where),) if 0 < len(where.encode()) <= 1024 else ()
    return Entity(
        key, scheme, "security.report", title[:400], {k: v for k, v in props.items() if v}, numbers
    )


def _link(kind: str, from_key: str, to_key: str, derived_by: str = "") -> Relationship:
    """``derived_by`` says how this reader worked the relationship out, when the publisher does
    not state it as one: such an assertion is the reader's, and says so."""
    props = {"derived_by": derived_by} if derived_by else {}
    return Relationship(f"{from_key}|{kind}|{to_key}", f"security.{kind}", from_key, to_key, props)


# --- Malpedia -------------------------------------------------------------------------------

_ENTRY = re.compile(r"^@\w+\{([^,\s]+),\n(.*?)\n\}", re.MULTILINE | re.DOTALL)
_FIELD = re.compile(r"^\s*(\w+) = \{(.*?)\},?$", re.MULTILINE)
#: What the first part of a family's id says it runs on, where it is no plain word.
_RUNS_ON = {
    "win": "Windows",
    "elf": "Linux",
    "osx": "macOS",
    "apk": "Android",
    "ios": "iOS",
    "js": "JavaScript",
    "ps1": "PowerShell",
    "py": "Python",
    "jar": "Java",
    "vbs": "VBScript",
    "php": "PHP",
    "asp": "ASP",
    "aix": "AIX",
}


def gather_malpedia(fetch: Callable[..., bytes], spec: DatasetSpec) -> bytes:
    """The families, the groups and the library of reports in one document."""
    base = spec.url.rstrip("/")
    try:
        parts = {p: json.loads(fetch(f"{base}/{p}")) for p in ("version", "families", "actors")}
        library = fetch(f"{base}/bib").decode("utf-8")
    except ValueError as exc:
        raise UnreadableDataset(f"not Malpedia's answer: {exc!r}") from exc
    return json.dumps({**parts, "library": library}, sort_keys=True).encode()


def _library(text: str) -> dict[str, dict[str, str]]:
    """The reports of a BibTeX library by their key."""
    return {m[1]: dict(_FIELD.findall(m[2])) for m in _ENTRY.finditer(text)}


def _written(entry: Mapping[str, str]) -> str:
    return entry.get("organization") or entry.get("institution") or entry.get("author") or ""


def read_malpedia(raw: bytes) -> Release:
    """Malware families, the groups that Malpedia says use them, and the reports it lists for
    either. A report it ties to no malware and no group is left out: nothing would lead to it."""
    things: dict[str, Entity] = {}
    links: dict[str, Relationship] = {}
    skipped: Counter[str] = Counter()
    try:
        doc = json.loads(raw)
        library, actors = _library(doc["library"]), doc["actors"]
        ids = {name: f"id:object:misp:{a['uuid']}" for name, a in actors.items()}
        by_url = {e["url"]: key for key, e in library.items() if e.get("url")}
        on: dict[str, set[str]] = {}
        rows_read = Rows(skipped)
        for key, family in doc["families"].items():
            with rows_read.one():
                label = str(family.get("common_name") or key).strip()
                runs_on = key.partition(".")[0]
                props = {
                    "description": str(family.get("description") or "").strip()[:4000],
                    "aliases": sorted(set(family.get("alt_names") or ()) - {"", label}),
                    "platforms": [_RUNS_ON.get(runs_on, runs_on)],
                    "url": f"https://malpedia.caad.fkie.fraunhofer.de/details/{key}",
                }
                kept = {k: v for k, v in props.items() if v}
                things[key] = Entity(key, "malpedia", "security.malware", label, kept)
                for actor in family.get("attribution") or ():
                    if actor in ids:
                        link = _link("uses", ids[actor], key)
                        links[link.key] = link
                    else:
                        skipped["group that is not in the list of groups"] += 1
                for report in family.get("library_entries") or ():
                    on.setdefault(report, set()).add(key)
        rows_read.check()
        for actor, row in actors.items():
            for url in (row.get("meta") or {}).get("refs") or ():
                if url in by_url:
                    on.setdefault(by_url[url], set()).add(ids[actor])
        rows_read = Rows(skipped)
        for key, subjects in on.items():
            with rows_read.one():
                entry = library.get(key)
                if entry is None:
                    skipped["report that is not in the library"] += 1
                    continue
                things[key] = _report(
                    key,
                    "malpedia-library",
                    entry["title"].strip("{}").strip() or key,
                    entry.get("url", ""),
                    entry.get("date", ""),
                    _written(entry),
                    entry.get("language", ""),
                )
                for subject in subjects:
                    link = _link("covers", key, subject)
                    links[link.key] = link
        rows_read.check()
        skipped["report on no malware and no group"] = len(library.keys() - on.keys())
        version, when = doc["version"]["version"], doc["version"]["date"]
        released = datetime.fromisoformat(when.replace("Z", "+00:00"))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise UnreadableDataset(f"not Malpedia's list: {exc!r}") from exc
    if not links:
        raise UnreadableDataset("the list ties no report to anything")
    return Release(str(version), released, tuple(things.values()), tuple(links.values()), +skipped)


# --- ORKL -----------------------------------------------------------------------------------

#: The service gives a hundred reports at a time, the latest first.
_PAGE = 100
_MOST_PAGES = 40
#: How far back a report is read. The source keeps those that were read before.
_DAYS = 365
_KEPT = ("sha1_hash", "title", "authors", "language", "references", "file_creation_date")


def gather_orkl(fetch: Callable[..., bytes], spec: DatasetSpec) -> bytes:
    """What ORKL knows of the last year's reports, without their texts, and the ids of the groups
    that it names. Reports of one day come in another order each time, so a run misses about one in
    a hundred between two pages; the source keeps what it has, and the next runs fill it up."""
    since = (date.today() - timedelta(days=_DAYS)).isoformat()
    rows: dict[str, dict[str, Any]] = {}
    names: dict[str, set[str]] = {}
    try:
        for page in range(_MOST_PAGES):
            ask = f"limit={_PAGE}&offset={page * _PAGE}&order_by=file_creation_date&order=desc"
            found = json.loads(fetch(f"{spec.url}?{ask}"))["data"] or []
            for row in found:
                if row["file_creation_date"] >= since:
                    called = {
                        str(n)
                        for a in row.get("threat_actors") or ()
                        for n in (a.get("main_name"), *(a.get("aliases") or ()))
                        if n
                    }
                    pdf = (row.get("files") or {}).get("pdf") or ""
                    kept = {k: row.get(k) for k in _KEPT}
                    rows[row["sha1_hash"]] = {**kept, "pdf": pdf, "named": sorted(called)}
            if len(found) < _PAGE or found[-1]["file_creation_date"] < since:
                break
        for actor in json.loads(fetch(_GALAXY))["values"]:
            for n in (actor["value"], *((actor.get("meta") or {}).get("synonyms") or ())):
                names.setdefault(str(n), set()).add(actor["uuid"])
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise UnreadableDataset(f"not ORKL's list of reports: {exc!r}") from exc
    groups = {n: next(iter(who)) for n, who in names.items() if len(who) == 1}
    doc = {"reports": [rows[k] for k in sorted(rows)], "groups": groups}
    return json.dumps(doc, sort_keys=True).encode()


def _in_title(names: Iterable[str], title: str) -> list[str]:
    return [n for n in names if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", title)]


def read_orkl(raw: bytes) -> Release:
    """Reports, each on the groups that its own title names. ORKL finds groups by their names in the
    text, so a report with a cron job in it is on the group Cron: what the title does not name is
    counted and left out."""
    things: dict[str, Entity] = {}
    links: dict[str, Relationship] = {}
    skipped: Counter[str] = Counter()
    latest = ""
    try:
        doc = json.loads(raw)
        groups: Mapping[str, str] = doc["groups"]
        rows_read = Rows(skipped)
        for row in doc["reports"]:
            with rows_read.one():
                key, title = row["sha1_hash"], " ".join(str(row["title"] or "").split())
                if not title:
                    skipped["report without a title"] += 1
                    continue
                day = row["file_creation_date"][:10]
                latest = max(latest, day)
                url = next((r for r in row.get("references") or () if r.startswith("http")), "")
                by, language = str(row.get("authors") or ""), str(row.get("language") or "")
                pdf = str(row.get("pdf") or "")
                things[key] = _report(key, "orkl", title, url or pdf, day, by[:200], language, pdf)
                known = [n for n in row["named"] if n in groups]
                told = {groups[n] for n in _in_title(known, title)}
                for group in told:
                    link = _link(
                        "covers",
                        key,
                        f"id:object:misp:{group}",
                        "the report's title names the group; the library ties them only by text",
                    )
                    links[link.key] = link
                if known and not told:
                    skipped["report whose title names none of the groups found in its text"] += 1
        rows_read.check()
        released: Optional[datetime] = None
        if latest:
            released = datetime.fromisoformat(latest).replace(tzinfo=timezone.utc)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise UnreadableDataset(f"not ORKL's list of reports: {exc!r}") from exc
    if not things:
        raise UnreadableDataset("the list holds no report")
    return Release(latest, released, tuple(things.values()), tuple(links.values()), skipped)


dataset_readers: Mapping[str, Reader] = {
    "malpedia": Reader(read=read_malpedia, gather=gather_malpedia),
    "orkl": Reader(read=read_orkl, gather=gather_orkl),
}


EXTENSION = Extension(
    name=name,
    entity_types=entity_types,
    relationship_types=relationship_types,
    dataset_readers=dataset_readers,
    vocabulary_version=version,
)
