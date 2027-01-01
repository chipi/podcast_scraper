"""Keep the datasets that publishers put out up to date: the ``knowledge`` data job.

It fetches each source on the list (``knowledge_sources``), and those that a publisher has newly put
out (``Reader.discover``), and loads what changed. The same bytes write nothing. A file that is
refused, older or much smaller than the one held, is reported and leaves the one held in place.
What is loaded is shown only when an operator says so: for one dataset (``knowledge show``), or once
for all the sources that are kept up to date, by setting ``PODCAST_KNOWLEDGE_SHOW`` to who agreed to
them and when. How the data is used, commercially or not, is for whoever runs the platform to
decide: no source is held back for its terms. The run reports what the list notes of each source's
terms (``terms_notes``). What somebody decided on a dataset stands: one set to ``no`` stays hidden.

The jobs worker has the job only when its schedule names it::

    data_jobs:
      - name: knowledge-daily
        cron: "30 5 * * *"
        kind: knowledge
        enabled: true
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlsplit

import httpx
from sqlalchemy import select
from sqlalchemy.engine import Connection, Engine

from podcast_scraper.extensions import DataJob, JobRun
from podcast_scraper.knowledge_data import DatasetSpec, Reader, Release, UnreadableDataset

logger = logging.getLogger(__name__)

KIND = "knowledge"
#: Set where an operator agreed to these sources beforehand; its value is kept as the reason.
ENV_SHOW = "PODCAST_KNOWLEDGE_SHOW"
#: A dataset's file is read whole into memory.
MAX_BYTES = 256 * 1024 * 1024
_CHUNK = 1024 * 1024

Fetch = Callable[..., bytes]


def fetch(url: str, headers: Optional[Mapping[str, str]] = None) -> bytes:
    """The bytes at ``url``; :class:`UnreadableDataset` when it does not answer or is too large.
    No more than the limit is read: the answer is taken in pieces."""
    from podcast_scraper.rss.downloader import fetch_url

    answer = fetch_url(
        url, "podcast-scraper", 120, stream=True, extra_headers=dict(headers or {}) or None
    )
    if answer is None:
        raise UnreadableDataset(f"{url} could not be fetched")
    if headers and _origin(str(answer.url)) != _origin(url):
        # What was sent with the request went on to where it was sent: say so, loudly.
        answer.close()
        raise UnreadableDataset(
            f"{url} sent us on to {_origin(str(answer.url))[1]}: a source that is asked with a "
            "key must answer from its own address"
        )
    parts, size = [], 0
    try:
        for part in answer.iter_bytes(chunk_size=_CHUNK):
            size += len(part)
            if size > MAX_BYTES:
                raise UnreadableDataset(f"{url} is larger than {MAX_BYTES} bytes")
            parts.append(part)
    except (httpx.HTTPError, OSError) as exc:
        raise UnreadableDataset(f"{url} could not be read: {type(exc).__name__}") from exc
    finally:
        answer.close()
    return b"".join(parts)


def _origin(url: str) -> tuple[str, str, int]:
    """Where a request goes: how, to which host, at which port."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    return (
        scheme,
        (parts.hostname or "").lower(),
        parts.port or {"http": 80, "https": 443}.get(scheme, 0),
    )


def fetched(reader: Reader, spec: DatasetSpec, fetching: Fetch = fetch) -> bytes:
    """A dataset's file, or its parts as one, asked for with what a private source needs. That is
    sent to the source's own address only, the same host by the same way and port: a reader may
    also ask another publisher, who is not to see the key, and a key is not sent in the clear to
    a source that is listed as encrypted."""

    if spec.missing:
        raise UnreadableDataset(spec.missing)

    def ask(url: str, headers: Optional[Mapping[str, str]] = None) -> bytes:
        own = spec.headers if _origin(url) == _origin(spec.url) else {}
        carried = {**own, **(headers or {})}
        return fetching(url, carried) if carried else fetching(url)

    return reader.gather(ask, spec) if reader.gather is not None else ask(spec.url)


def read(reader: Reader, spec: DatasetSpec, raw: bytes) -> tuple[Release, str]:
    """What the reader makes of the file, checked against its mapping, and the version of the
    reading: the reader's, and the mapping's after a plus.

    The mapping is the whole truth about what a source can state: a reader stating a type its
    mapping does not declare is refused (:class:`knowledge_mappings.MappingError`), and so is a
    reader that names a mapping which is not there. The reader and the check read one and the
    same set of mappings. Only a reader that names none, as a test's own does, is not checked."""
    from podcast_scraper import knowledge_mappings

    name = reader.mapping or spec.reader
    if not name:
        return reader.read(raw), reader.version
    mappings = knowledge_mappings.current()
    mapping = mappings.get(name)
    if mapping is None:
        raise knowledge_mappings.MappingError(
            f"the reader {name!r} has no mapping: `knowledge mappings show` lists those there are"
        )
    with knowledge_mappings.within(mappings):
        release = reader.read(raw)
    knowledge_mappings.check(
        mapping,
        sorted({e.entity_type for e in release.entities}),
        sorted({r.type for r in release.relationships}),
    )
    return release, f"{reader.version}+{mapping.version}"


def known() -> dict[str, tuple[Reader, DatasetSpec]]:
    """``name -> (reader, dataset)``: the listed sources in their order (``knowledge_sources``),
    then those that a module declares itself."""
    from podcast_scraper import knowledge_sources
    from podcast_scraper.extensions import load_extensions

    readers: dict[str, Reader] = {}
    declared: dict[str, tuple[Reader, DatasetSpec]] = {}
    for module in sorted(load_extensions(), key=lambda e: e.name):
        for kind, reader in module.dataset_readers.items():
            if kind in readers:
                raise ValueError(f"reader {kind!r} is declared twice")
            readers[kind] = reader
            for name, spec in reader.datasets.items():
                if name in declared:
                    raise ValueError(f"dataset {name!r} is declared twice")
                declared[name] = (reader, replace(spec, reader=kind))
    out = knowledge_sources.datasets(readers)
    both = sorted(out.keys() & declared.keys())
    if both:
        raise ValueError(f"listed as a source and declared by a module: {', '.join(both)}")
    return {**out, **declared}


@dataclass
class RefreshReport:
    """What one refresh did, by dataset: ``loaded``, ``unchanged``, or why it failed."""

    datasets: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    #: Those that this run showed for the first time.
    shown: list[str] = field(default_factory=list)
    #: What the list notes of the terms of those that this run showed: to read, not a refusal.
    terms_notes: dict[str, str] = field(default_factory=dict)
    #: The entities of different datasets that are one, as stored after this run.
    same: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """The report as plain values."""
        return {
            "datasets": self.datasets,
            "failed": self.failed,
            "shown": self.shown,
            "terms_notes": self.terms_notes,
            "same": self.same,
        }


def _wanted(fetching: Fetch, report: RefreshReport) -> dict[str, tuple[Reader, DatasetSpec, str]]:
    """The datasets to look at, by ``provider/dataset`` and in the order of the list, each with the
    name it is listed under. A source that is a publisher's list stands for the datasets on it, not
    for one itself."""
    out: dict[str, tuple[Reader, DatasetSpec, str]] = {}
    for listed, (reader, spec) in known().items():
        name = f"{spec.provider}/{spec.dataset_id}"
        if not spec.refresh:
            continue
        if reader.discover is None:
            out[name] = (reader, spec, listed)
            continue
        try:
            found = reader.discover(fetching, spec)
        except Exception as exc:  # noqa: BLE001 - one publisher's page must not stop the others
            logger.warning("knowledge: %s: looking for its datasets failed: %s", name, exc)
            report.failed[name] = str(exc) or type(exc).__name__
            continue
        for each in found.values():
            # The list is where the source is declared: its authority is the one that counts.
            mine = replace(
                each,
                show=spec.show,
                terms_note=spec.terms_note,
                authority=spec.authority,
                asserts=spec.asserts,
                reader=spec.reader,
            )
            out[f"{each.provider}/{each.dataset_id}"] = (reader, mine, listed)
    return out


def dated(release: Release, spec: DatasetSpec) -> Release:
    """The release with the day until which each of its events is one to look at, for a source that
    says for how long its events matter."""
    if spec.matters_days is None:
        return release
    from podcast_scraper.knowledge_types import registry

    kinds = {name for name, kind in registry().entity_types.items() if kind.harmful}
    things = []
    for thing in release.entities:
        last = str(thing.props.get("seen_until") or thing.props.get("known_on") or "")
        if thing.entity_type in kinds and len(last) == 10:
            until = date.fromisoformat(last) + timedelta(days=spec.matters_days)
            thing = replace(thing, props={**thing.props, "matters_until": until.isoformat()})
        things.append(thing)
    return replace(release, entities=tuple(things))


def _undecided(conn: Connection, spec: DatasetSpec) -> bool:
    from podcast_scraper.db.schema import datasets as d

    here = (d.c.provider == spec.provider, d.c.dataset_id == spec.dataset_id)
    return conn.execute(select(d.c.show).where(*here)).scalar_one_or_none() == "to_verify"


def _show_agreed(conn: Connection, spec: DatasetSpec, basis: str) -> bool:
    """Show a dataset that nobody has decided on yet. Whether it did."""
    from podcast_scraper.db import knowledge_store as store

    if not _undecided(conn, spec):
        return False
    stated = {"licence": spec.licence, "licence_url": spec.licence_url}
    store.set_show(
        conn,
        spec.provider,
        spec.dataset_id,
        by="knowledge job",
        show="yes",
        basis=basis,
        **{name: value for name, value in stated.items() if value},
    )
    return True


def refresh(
    engine: Engine,
    *,
    fetching: Fetch = fetch,
    outcome: Optional[Callable[..., None]] = None,
) -> RefreshReport:
    """Fetch and load every source that is kept up to date, each in its own transaction, so that
    one that fails leaves the others loaded. No connection is held while a file is fetched."""
    from podcast_scraper import (
        knowledge_mappings,
        knowledge_reference,
        knowledge_settings,
        knowledge_sources,
        ontology,
    )
    from podcast_scraper.db import knowledge_same, knowledge_store as store

    report = RefreshReport()
    agreed = os.environ.get(ENV_SHOW, "").strip()
    with store.writing(engine, "refresh"):
        # Filled before the list of sources is checked against it, and under the writers' lease.
        with engine.begin() as conn:
            types = ontology.for_writing(conn)
            knowledge_mappings.ensure(conn)
            knowledge_reference.ensure(conn)
            knowledge_settings.ensure(conn)
            knowledge_sources.ensure(conn)
            # The mappings of the database this run writes to, and no other process's view.
            mappings = {m.name: m for m in knowledge_mappings.stored(conn)}
        knowledge_mappings.forget()
        knowledge_reference.forget()
        knowledge_settings.forget()
        with ontology.within(types), knowledge_mappings.within(mappings):
            wanted = _wanted(fetching, report)
            _load_each(engine, wanted, report, types, agreed, fetching, outcome)
            try:
                # What is one entity depends on every dataset: worked out once, over what is
                # loaded.
                with engine.begin() as conn:
                    report.same = knowledge_same.rebuild(conn, list(wanted))
            except Exception as exc:  # noqa: BLE001 - reported as the datasets are
                logger.warning("knowledge: joins: %s", exc)
                report.failed["joins"] = str(exc) or type(exc).__name__
    return report


def _load_each(
    engine: Engine,
    wanted: Mapping[str, tuple[Reader, DatasetSpec, str]],
    report: RefreshReport,
    types: Any,
    agreed: str,
    fetching: Fetch,
    outcome: Optional[Callable[..., None]],
) -> None:
    """Fetch and load each dataset in a transaction of its own; no connection is held while a
    file is fetched."""
    from podcast_scraper.db import knowledge_store as store

    for name, (reader, spec, _listed) in wanted.items():
        try:
            raw = fetched(reader, spec, fetching)
            stated, version = read(reader, spec, raw)
            release = dated(stated, spec)
            file = store.Fetched(raw, spec.url, datetime.now(timezone.utc), version)
            with engine.begin() as conn:
                done = store.load_release(conn, spec, release, file, types)
                basis = agreed or ("agreed where the source is listed" if spec.show else "")
                if basis and _show_agreed(conn, spec, basis):
                    report.shown.append(name)
                    if spec.terms_note:
                        report.terms_notes[name] = spec.terms_note
        except Exception as exc:  # noqa: BLE001 - reported by dataset; the run then fails as one
            logger.warning("knowledge: %s: %s", name, exc)
            report.failed[name] = str(exc) or type(exc).__name__
        else:
            report.datasets[name] = "unchanged" if done.unchanged else "loaded"
        if outcome is not None:
            why = report.failed.get(name)
            outcome(name, "failed" if why else report.datasets[name], why)


def _run(run: JobRun) -> None:
    from podcast_scraper.db.engines import pipeline_rw_engine

    report = refresh(pipeline_rw_engine(), outcome=run.outcome)
    run.record(
        {
            "loaded": sum(v == "loaded" for v in report.datasets.values()),
            "unchanged": sum(v == "unchanged" for v in report.datasets.values()),
            "failed": len(report.failed),
        }
    )
    if report.failed:
        raise RuntimeError(f"{len(report.failed)} not loaded: {', '.join(sorted(report.failed))}")


JOB = DataJob(run=_run, max_attempts=3, backoff_s=900.0, writes_corpus=True)
