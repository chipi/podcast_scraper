"""Keep the datasets that publishers put out up to date: the ``knowledge`` data job.

It fetches each source that asks for it (``DatasetSpec.refresh``) and those a publisher has newly
put out (``Reader.discover``), and loads what changed. The same bytes write nothing. A file that is
refused, older or much smaller than the one held, is reported and leaves the one held in place.
What is loaded is shown only when an operator says so: for one dataset (``knowledge show``), or once
for all the sources that are kept up to date, by setting ``PODCAST_KNOWLEDGE_SHOW`` to who agreed to
them and when. What somebody decided on a dataset stands: one set to ``no`` stays hidden.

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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from sqlalchemy import select
from sqlalchemy.engine import Connection, Engine

from podcast_scraper.extensions import DataJob, JobRun
from podcast_scraper.knowledge_data import DatasetSpec, Reader, UnreadableDataset

logger = logging.getLogger(__name__)

KIND = "knowledge"
#: Set where an operator agreed to these sources beforehand; its value is kept as the reason.
ENV_SHOW = "PODCAST_KNOWLEDGE_SHOW"
#: A dataset's file is read whole into memory.
MAX_BYTES = 256 * 1024 * 1024

Fetch = Callable[[str], bytes]


def fetch(url: str) -> bytes:
    """The bytes at ``url``; :class:`UnreadableDataset` when it does not answer or is too large."""
    from podcast_scraper.rss.downloader import fetch_url

    answer = fetch_url(url, "podcast-scraper", 120)
    if answer is None:
        raise UnreadableDataset(f"{url} could not be fetched")
    if len(answer.content) > MAX_BYTES:
        raise UnreadableDataset(f"{url} is larger than {MAX_BYTES} bytes")
    return bytes(answer.content)


def known() -> dict[str, tuple[Any, Any]]:
    """``name -> (reader, dataset)`` of every module that declares readers."""
    from podcast_scraper.knowledge_types import modules

    out: dict[str, tuple[Any, Any]] = {}
    for module in modules():
        for reader in module.dataset_readers.values():
            for name, spec in reader.datasets.items():
                if name in out:
                    raise ValueError(f"dataset {name!r} is declared twice")
                out[name] = (reader, spec)
    return out


@dataclass
class RefreshReport:
    """What one refresh did, by dataset: ``loaded``, ``unchanged``, or why it failed."""

    datasets: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    #: Those that this run showed for the first time.
    shown: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """The report as plain values."""
        return {"datasets": self.datasets, "failed": self.failed, "shown": self.shown}


def _wanted(fetching: Fetch, report: RefreshReport) -> dict[str, tuple[Reader, DatasetSpec]]:
    """The sources to look at, by ``provider/dataset``. What a publisher lists now wins over the
    address written down here: a corrected report comes in a new file."""
    out: dict[str, tuple[Reader, DatasetSpec]] = {}
    readers: list[Reader] = []
    for reader, spec in known().values():
        if reader not in readers:
            readers.append(reader)
        if spec.refresh:
            out[f"{spec.provider}/{spec.dataset_id}"] = (reader, spec)
    for reader in readers:
        if reader.discover is None:
            continue
        try:
            found = reader.discover(fetching)
        except Exception as exc:  # noqa: BLE001 - one publisher's page must not stop the others
            logger.warning("knowledge: looking for new datasets failed: %s", exc)
            report.failed["looking for new datasets"] = str(exc) or type(exc).__name__
            continue
        for spec in found.values():
            out[f"{spec.provider}/{spec.dataset_id}"] = (reader, spec)
    return out


def _show_agreed(conn: Connection, spec: DatasetSpec, basis: str) -> bool:
    """Show a dataset that nobody has decided on yet. Whether it did."""
    from podcast_scraper.db import knowledge_store as store
    from podcast_scraper.db.schema import datasets as d

    here = (d.c.provider == spec.provider, d.c.dataset_id == spec.dataset_id)
    if conn.execute(select(d.c.show).where(*here)).scalar_one_or_none() != "to_verify":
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
    from podcast_scraper.db import knowledge_store as store
    from podcast_scraper.knowledge_types import registry

    report, types = RefreshReport(), registry()
    agreed = os.environ.get(ENV_SHOW, "").strip()
    for name, (reader, spec) in sorted(_wanted(fetching, report).items()):
        try:
            raw = fetching(spec.url)
            release = reader.read(raw)
            fetched = store.Fetched(raw, spec.url, datetime.now(timezone.utc))
            with engine.begin() as conn:
                done = store.load_release(conn, spec, release, fetched, types)
                if agreed and _show_agreed(conn, spec, agreed):
                    report.shown.append(name)
        except Exception as exc:  # noqa: BLE001 - reported by dataset; the run then fails as one
            logger.warning("knowledge: %s: %s", name, exc)
            report.failed[name] = str(exc) or type(exc).__name__
        else:
            report.datasets[name] = "unchanged" if done.unchanged else "loaded"
        if outcome is not None:
            why = report.failed.get(name)
            outcome(name, "failed" if why else report.datasets[name], why)
    return report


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
