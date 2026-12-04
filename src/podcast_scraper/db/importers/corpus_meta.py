"""The corpus root's corpus-wide documents as ``corpus_meta`` rows (no-files verdicts, Player G7).

Each document is read whole by its one reader, so it is one row, keyed by name, holding the file's
JSON as written. ``search/metadata.json`` is not one of them: it is the LanceDB index's own sidecar
(608 MB on snapshot-prod-20261129, over a JSONB value's 255 MB) and stays beside the index.
``audio_time_maps.json`` is not one either: it is read one episode at a time, so the items import
keeps each episode's entry as its ``audio_time_map`` sidecar.

The import is for the cut-over: a key already holding another value is refused and listed, not
overwritten, so a re-run over a corpus whose manifest or run summary has moved since keeps the
stored row and says so.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import bindparam, select
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DataError

from podcast_scraper.db.schema import corpus_meta

#: ``corpus_meta`` key to the file under the corpus root it is read from.
CORPUS_META_FILES = {
    "corpus_manifest": "corpus_manifest.json",
    "corpus_run_summary": "corpus_run_summary.json",
    "derivation_fingerprints": "derivation_fingerprints.json",
    "overrides": "overrides.json",
    "interest_index": "search/interest_index.json",
    "ad_signatures": "search/ad_signatures.json",
    # Where Common's naming-coverage hook writes it (its SNAPSHOT_RELPATH).
    "naming_coverage": ".podcast_scraper/naming_coverage.json",
    "audio_timing_drift": "audio_timing_drift.json",
}


@dataclass
class MetaWritten:
    """The keys :func:`import_corpus_meta` wrote and the files it refused, with why."""

    keys: list[str] = field(default_factory=list)
    refused: list[tuple[str, str]] = field(default_factory=list)


def import_corpus_meta(conn: Connection, corpus_root: Path) -> MetaWritten:
    """Write each of :data:`CORPUS_META_FILES` present under ``corpus_root`` as its key's row, in
    the caller's transaction, each in its own savepoint. A missing file writes nothing; an equal row
    (as Postgres compares JSONB) is left as it is. A file that is not JSON, holds a value JSONB
    cannot (NaN, Infinity, ``\\u0000``), or whose key already holds another value, is refused and
    listed, and the stored row is kept. Any key written bumps ``corpus_revision``."""
    out = MetaWritten()
    root = Path(corpus_root)
    for key, relpath in CORPUS_META_FILES.items():
        path = root / relpath
        if not path.is_file():
            continue
        try:
            value: Any = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            out.refused.append((relpath, f"not JSON: {exc}"))
            continue
        savepoint = conn.begin_nested()
        try:
            # A typed bind: a bare None would compile to IS NULL, which a stored JSON null is not.
            probe = corpus_meta.c.value == bindparam(None, value, type_=corpus_meta.c.value.type)
            same = conn.execute(select(probe).where(corpus_meta.c.key == key)).first()
            if same is None:
                conn.execute(corpus_meta.insert().values(key=key, value=value))
        except DataError as exc:
            savepoint.rollback()
            out.refused.append((relpath, f"JSONB cannot hold it: {exc.orig}"))
            continue
        savepoint.commit()
        if same is None:
            out.keys.append(key)
        elif not same[0]:
            out.refused.append((relpath, f"corpus_meta {key} already holds another value"))
    if out.keys:
        from podcast_scraper.upgrade.rows import bump_corpus_revision

        # The catalog token reads the revision, so a reader caching a corpus_meta value on it
        # (the Player's interest index) sees a write without reading the value per request.
        bump_corpus_revision(conn)
    return out
