"""``archive replace``: overwrite a cold object with the local original of the guid's latest run
(item 76).

The archive key is ``sha256(guid)``, not the content, and the upload dedupes on key existence, so
the object cold holds under a guid is whichever download reached it first. Prod found 31 local
audio files whose size differs from their cold copy. For 22 of them the local file belongs to the
latest run, the run that produced the episode's current transcript, and cold holds an older
download; for 9 the local file is from an older run.

* **Group A**: the local file is the one the latest run names (``runs.GuidRuns.latest_file``) and
  its size differs from cold's. ``--apply`` replaces the cold object through
  ``StorageBackend.replace`` (a temporary key, a size check, a sha256 check, then a move over the
  old object) and appends a receipt of what it overwrote to
  ``.podcast_scraper/audio-archive-replacements.jsonl``.
* **Group B**: the local file is an older run's, or no run names it. Reported, never written: an
  older run's bytes are not the ones that made the current transcript.
* A guid whose latest run cannot be told (``runs.GuidRuns.ambiguous``) is refused, and so is a
  local file whose extension is not the cold key's (a replace would create a second key).

A dry run (the default) lists what ``--apply`` would replace and writes nothing.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..utils.storage_backend import StorageBackendError
from .backfill import already_archived, record_replace_provenance
from .runs import GuidRuns, index_runs

logger = logging.getLogger(__name__)

RECEIPTS_FILE = "audio-archive-replacements.jsonl"

WOULD_REPLACE = "would_replace"
REPLACED = "replaced"
REFUSED = "refused"
FAILED = "failed"
REPORT_ONLY = "report_only"

GROUP_A = "A"
GROUP_B = "B"


@dataclass
class Entry:
    """One key whose local file and cold object differ in size."""

    guid: str
    rel_key: str
    group: str
    status: str
    cold_size: int
    cold_modtime: str = ""
    local_path: Optional[str] = None
    local_size: int = 0
    reason: str = ""
    new_sha256: str = ""


def _receipts_path(corpus_dir: str) -> str:
    return os.path.join(corpus_dir, ".podcast_scraper", RECEIPTS_FILE)


def _append_receipt(corpus_dir: str, row: Dict[str, Any]) -> None:
    path = _receipts_path(corpus_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _size(path: Any) -> int:
    try:
        return int(os.path.getsize(path))
    except OSError:
        return 0


def _entries_for(guid: str, runs: GuidRuns, cold_key: str, backend: Any) -> List[Entry]:
    cold = backend.stat(cold_key)
    latest = runs.latest_file()
    local = [str(p) for p in runs.other_files()] + ([str(latest)] if latest else [])
    if not local:
        return []
    if cold is None:
        return [Entry(guid, cold_key, GROUP_A, REFUSED, 0, reason="cold size cannot be read")]
    if runs.ambiguous:
        if all(_size(p) == cold.size for p in local):
            return []
        return [
            Entry(
                guid,
                cold_key,
                GROUP_A,
                REFUSED,
                cold.size,
                cold.modtime,
                reason=f"latest run cannot be told: {runs.ambiguous}",
            )
        ]
    out: List[Entry] = []
    if latest is not None and _size(latest) != cold.size:
        entry = Entry(
            guid,
            cold_key,
            GROUP_A,
            WOULD_REPLACE,
            cold.size,
            cold.modtime,
            local_path=str(latest),
            local_size=_size(latest),
        )
        if entry.local_size <= 0:
            entry.status, entry.reason = REFUSED, "the local file is empty"
        elif os.path.splitext(str(latest))[1].lower() != os.path.splitext(cold_key)[1].lower():
            entry.status = REFUSED
            entry.reason = (
                "the local extension differs from the cold key's; a replace would add a key"
            )
        out.append(entry)
    for other in runs.other_files():
        if _size(other) != cold.size:
            out.append(
                Entry(
                    guid,
                    cold_key,
                    GROUP_B,
                    REPORT_ONLY,
                    cold.size,
                    cold.modtime,
                    local_path=str(other),
                    local_size=_size(other),
                    reason=(
                        "not the latest run's file"
                        if latest is not None
                        else "not the latest run's file, and that file is not on disk"
                    ),
                )
            )
    return out


def plan_replace(corpus_dir: str, backend: Any) -> List[Entry]:
    """Every key whose local audio differs in size from cold's object: group A (replaceable),
    refused, and group B (report only). Reads the corpus and the backend; writes nothing."""
    entries: List[Entry] = []
    for guid, runs in sorted(index_runs(corpus_dir).items()):
        try:
            cold_key = already_archived(backend, guid)
            if cold_key is None:
                continue
            entries.extend(_entries_for(guid, runs, cold_key, backend))
        except Exception as exc:  # noqa: BLE001 - one bad key must not end the listing
            logger.error("archive replace: could not plan guid=%s: %s", guid, exc)
    return entries


def apply_replace(corpus_dir: str, backend: Any, entries: List[Entry]) -> List[Entry]:
    """Replace each ``would_replace`` entry and receipt it. A failed or refused one leaves its
    cold object as it was and says why in ``reason``. Statuses are updated in place."""
    for entry in entries:
        if entry.status != WOULD_REPLACE or entry.local_path is None:
            continue
        before = backend.stat(entry.rel_key)
        if before is None:
            entry.status, entry.reason = REFUSED, "the cold object cannot be read"
            continue
        if (before.size, before.modtime) != (entry.cold_size, entry.cold_modtime):
            entry.status, entry.reason = REFUSED, "cold changed since the listing"
            continue
        if _size(entry.local_path) != entry.local_size:
            entry.status, entry.reason = REFUSED, "the local file changed since the listing"
            continue
        try:
            done = backend.replace(entry.local_path, entry.rel_key)
        except StorageBackendError as exc:
            entry.status, entry.reason = FAILED, str(exc)
            continue
        if done is None:
            entry.status, entry.reason = FAILED, "not replaced (see the log); cold unchanged"
            continue
        after = backend.stat(entry.rel_key)
        if after is None or after.size != entry.local_size:
            entry.status = FAILED
            entry.reason = "the stored size is not the local file's after the move"
            continue
        entry.status, entry.new_sha256 = REPLACED, done.sha256
        row = {
            "guid": entry.guid,
            "rel_key": entry.rel_key,
            "source_path": entry.local_path,
            "old_size": before.size,
            "old_modtime": before.modtime,
            "new_size": after.size,
            "new_sha256": done.sha256,
            "backup_key": done.backup_key,
            "replaced_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "origin": "archive_replace_latest_run",
        }
        try:
            _append_receipt(corpus_dir, row)
            record_replace_provenance(
                corpus_dir,
                guid=entry.guid,
                rel_key=entry.rel_key,
                source_path=entry.local_path,
                nbytes=after.size,
            )
        except OSError as exc:
            entry.reason = f"REPLACED but the receipt could not be written ({exc}): {row}"
            entry.status = FAILED
    return entries


def format_report(entries: List[Entry], *, applied: bool) -> str:
    """Operator-facing listing: group A with each key's status, then group B, then the totals."""
    lines: List[str] = []
    a = [e for e in entries if e.group == GROUP_A]
    b = [e for e in entries if e.group == GROUP_B]
    lines.append(f"group A: the latest run's local file differs from cold ({len(a)})")
    for e in a:
        lines.append(
            f"  {e.status:<13} {e.rel_key}  local {e.local_size}  cold {e.cold_size} "
            f"({e.cold_modtime or 'no modtime'})" + (f"  -- {e.reason}" if e.reason else "")
        )
    lines.append(f"group B: an older run's local file differs from cold, report only ({len(b)})")
    for e in b:
        lines.append(
            f"  {e.status:<13} {e.rel_key}  local {e.local_size}  cold {e.cold_size}  "
            f"{e.local_path}  -- {e.reason}"
        )
    counts: Dict[str, int] = {}
    for e in a:
        counts[e.status] = counts.get(e.status, 0) + 1
    verb = "" if applied else " (dry run, nothing written)"
    lines.append(
        "archive replace"
        + verb
        + ": "
        + ", ".join(f"{counts.get(s, 0)} {s}" for s in (WOULD_REPLACE, REPLACED, REFUSED, FAILED))
        + f"; {len(b)} group B"
    )
    return "\n".join(lines)
