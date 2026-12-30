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
* **Group B**: the local file is an older run's, or no run names it. Cold is never written for it:
  an older run's bytes are not the ones that made the current transcript. The plan checks cold
  against the latest run instead. When the latest run's file is on disk and its size and sha256
  equal cold's object, cold holds the latest run's bytes and the older file is a stale copy
  (``stale_local``). Otherwise the row is ``refused`` (sha256 differs, the sizes differ, cold's
  sha256 cannot be read) or, when the latest run's file is not on disk, ``report_only``: cold
  cannot be checked against the latest run. Only B rows are hashed; group A rows never are.
  ``--remove-stale`` deletes each ``stale_local`` file, after re-checking right before the delete
  that cold's size and modtime are those of the plan, that the latest run's file and cold still
  agree on size and sha256, and that the stale file is the size that was planned. It appends a
  receipt to ``.podcast_scraper/audio-archive-stale-removals.jsonl``. A failed check refuses that
  one removal and deletes nothing. The latest run's file is never removed.
* A guid whose latest run cannot be told (``runs.GuidRuns.ambiguous``) is refused, and so is a
  local file whose extension is not the cold key's (a replace would create a second key).

A dry run (the default) lists what ``--apply`` would replace and what ``--remove-stale`` would
remove (and the bytes it frees), and writes nothing.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..utils.storage_backend import file_sha256, StorageBackendError
from .backfill import already_archived, list_cold, record_replace_provenance
from .runs import GuidRuns, index_runs

logger = logging.getLogger(__name__)

RECEIPTS_FILE = "audio-archive-replacements.jsonl"
STALE_RECEIPTS_FILE = "audio-archive-stale-removals.jsonl"

WOULD_REPLACE = "would_replace"
REPLACED = "replaced"
REFUSED = "refused"
FAILED = "failed"
REPORT_ONLY = "report_only"
STALE_LOCAL = "stale_local"
REMOVED = "removed"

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
    latest_path: Optional[str] = None
    cold_sha256: str = ""
    local_sha256: str = ""


def _receipts_path(corpus_dir: str, name: str = RECEIPTS_FILE) -> str:
    return os.path.join(corpus_dir, ".podcast_scraper", name)


def _append_receipt(corpus_dir: str, row: Dict[str, Any], name: str = RECEIPTS_FILE) -> None:
    path = _receipts_path(corpus_dir, name)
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


def _entries_for(
    guid: str, runs: GuidRuns, cold_key: str, backend: Any, scratch_dir: str
) -> List[Entry]:
    latest = runs.latest_file()
    local = [str(p) for p in runs.other_files()] + ([str(latest)] if latest else [])
    if not local:
        return []
    cold = backend.stat(cold_key)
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
    verdict: Optional[tuple] = None  # (status, reason, cold_sha256), decided once per guid
    for other in runs.other_files():
        if _size(other) == cold.size:
            continue
        if verdict is None:
            verdict = _stale_verdict(latest, cold.size, cold_key, backend, scratch_dir)
        status, reason, cold_sha = verdict
        local_sha = ""
        if status == STALE_LOCAL:
            try:
                local_sha = file_sha256(str(other))
            except OSError as exc:
                status, reason, cold_sha = REFUSED, f"the stale file cannot be read: {exc}", ""
        out.append(
            Entry(
                guid,
                cold_key,
                GROUP_B,
                status,
                cold.size,
                cold.modtime,
                local_path=str(other),
                local_size=_size(other),
                reason=reason,
                latest_path=str(latest) if latest else None,
                cold_sha256=cold_sha,
                local_sha256=local_sha,
            )
        )
    return out


def _stale_verdict(
    latest: Optional[Path], cold_size: int, cold_key: str, backend: Any, scratch_dir: str
) -> tuple:
    """Does cold hold the latest run's bytes? ``(status, reason, cold_sha256)``: ``stale_local``
    when the latest file's size and sha256 equal cold's, so an older run's file is a stale copy."""
    if latest is None:
        return (
            REPORT_ONLY,
            "cold cannot be checked against the latest run: its file is not on disk",
            "",
        )
    if _size(latest) != cold_size:
        return (REFUSED, "cold does not hold the latest run's file: the sizes differ", "")
    try:
        cold_sha = backend.sha256_of(cold_key, scratch_dir)
        latest_sha = file_sha256(str(latest))
    except (StorageBackendError, OSError) as exc:
        return REFUSED, f"a sha256 could not be read: {exc}", ""
    if not cold_sha:
        return REFUSED, "the cold object's sha256 cannot be read", ""
    if cold_sha != latest_sha:
        return REFUSED, "cold's sha256 differs from the latest run's file", ""
    return (
        STALE_LOCAL,
        "cold holds the latest run's bytes; this older file is a stale copy",
        cold_sha,
    )


def plan_replace(corpus_dir: str, backend: Any) -> List[Entry]:
    """Every key whose local audio differs in size from cold's object: group A (replaceable),
    refused, and group B (report only). Reads the corpus and the backend; writes nothing."""
    entries: List[Entry] = []
    scratch = os.path.join(corpus_dir, ".podcast_scraper", "tmp")
    listing = list_cold(backend)
    for guid, runs in sorted(index_runs(corpus_dir).items()):
        try:
            cold_key = already_archived(backend, guid, listing)
            if cold_key is None:
                continue
            entries.extend(_entries_for(guid, runs, cold_key, backend, scratch))
        except Exception as exc:  # noqa: BLE001 - one bad key must not end the listing
            logger.error("archive replace: could not plan guid=%s: %s", guid, exc)
    return entries


def apply_replace(corpus_dir: str, backend: Any, entries: List[Entry]) -> List[Entry]:
    """Replace each ``would_replace`` entry and receipt it. A failed or refused one leaves its
    cold object as it was and says why in ``reason``. Statuses are updated in place.

    The receipt holds the old object's sha256, read before the swap: the replace deletes the
    old bytes when it succeeds, so the receipt is the record of what was overwritten, not an
    undo. A replace whose old sha256 cannot be read is refused."""
    scratch = os.path.join(corpus_dir, ".podcast_scraper", "tmp")
    for entry in entries:
        if entry.status != WOULD_REPLACE or entry.local_path is None:
            continue
        # The slow read (a hash, maybe a download) comes first, and the quick stat checks after
        # it, so nothing slow sits between them and the swap.
        try:
            old_sha = backend.sha256_of(entry.rel_key, scratch)
        except (StorageBackendError, OSError) as exc:
            entry.status, entry.reason = (
                REFUSED,
                f"the cold object's sha256 could not be read: {exc}",
            )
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
        if not old_sha:
            entry.status, entry.reason = REFUSED, "the cold object's sha256 cannot be read"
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
            "old_sha256": old_sha,
            "new_size": after.size,
            "new_sha256": done.sha256,
            # The key that held the old object during the swap; deleted when it succeeds.
            "swap_key": done.swap_key,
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


def _stale_problem(entry: Entry, backend: Any, scratch_dir: str) -> Optional[str]:
    """Why this planned removal is not safe now, or None. Run right before the delete."""
    path, latest = entry.local_path, entry.latest_path
    if path is None or latest is None:
        return "the plan names no stale file or no latest run's file"
    if os.path.abspath(path) == os.path.abspath(latest):
        return "the stale file is the latest run's file"
    # The slow reads (hashes, a cold download) come first; the quick stat checks run last, so
    # nothing slow sits between them and the delete.
    try:
        cold_sha = backend.sha256_of(entry.rel_key, scratch_dir)
        latest_sha = file_sha256(latest)
        stale_sha = file_sha256(path)
    except (StorageBackendError, OSError) as exc:
        return f"a sha256 could not be read: {exc}"
    if not cold_sha or cold_sha != entry.cold_sha256:
        return "cold changed since the listing (its sha256 is not the planned one)"
    if latest_sha != cold_sha:
        return "the latest run's file changed since the listing (its sha256 is not cold's)"
    if stale_sha != entry.local_sha256:
        return "the stale file changed since the listing (its sha256 is not the planned one)"
    before = backend.stat(entry.rel_key)
    if before is None:
        return "the cold object cannot be read"
    if (before.size, before.modtime) != (entry.cold_size, entry.cold_modtime):
        return "cold changed since the listing"
    if _size(latest) != before.size:
        return "the latest run's file changed since the listing (its size is not cold's)"
    if _size(path) != entry.local_size:
        return "the stale file changed since the listing"
    return None


def remove_stale(corpus_dir: str, backend: Any, entries: List[Entry]) -> List[Entry]:
    """Delete each ``stale_local`` file and receipt it, after re-checking right before the delete
    that cold and the latest run's file still agree. A failed check refuses that one removal and
    deletes nothing. Returns the entries it tried; statuses are updated in place."""
    scratch = os.path.join(corpus_dir, ".podcast_scraper", "tmp")
    tried = [e for e in entries if e.group == GROUP_B and e.status == STALE_LOCAL]
    for entry in tried:
        problem = _stale_problem(entry, backend, scratch)
        if problem:
            entry.status, entry.reason = REFUSED, problem
            continue
        assert entry.local_path is not None and entry.latest_path is not None
        # The delete cannot be undone, so its receipt is written first: a file is never gone
        # without a record of what it was.
        try:
            row = {
                "guid": entry.guid,
                "rel_key": entry.rel_key,
                "removed_path": entry.local_path,
                "removed_size": entry.local_size,
                "removed_sha256": entry.local_sha256,
                "latest_path": entry.latest_path,
                "cold_sha256": entry.cold_sha256,
                "removed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            }
            _append_receipt(corpus_dir, row, STALE_RECEIPTS_FILE)
        except OSError as exc:
            entry.status, entry.reason = FAILED, f"receipt not written, nothing removed: {exc}"
            continue
        try:
            os.remove(entry.local_path)
        except OSError as exc:
            entry.status, entry.reason = FAILED, f"not removed: {exc}"
            failed = {"guid": entry.guid, "rel_key": entry.rel_key, "status": "not_removed"}
            try:
                _append_receipt(
                    corpus_dir, {**failed, "error": exc.strerror or str(exc)}, STALE_RECEIPTS_FILE
                )
            except OSError:
                entry.reason += "; the receipt says removed and must be corrected by hand"
            continue
        entry.status, entry.reason = REMOVED, "removed"
    return tried


def format_report(entries: List[Entry], *, applied: bool, remove_stale: bool = False) -> str:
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
    lines.append(f"group B: an older run's local file differs from cold ({len(b)})")
    for e in b:
        lines.append(
            f"  {e.status:<13} {e.rel_key}  local {e.local_size}  cold {e.cold_size}  "
            f"{e.local_path}  -- {e.reason}"
        )
    counts: Dict[str, int] = {}
    for e in a:
        counts[e.status] = counts.get(e.status, 0) + 1
    verb = "" if applied or remove_stale else " (dry run, nothing written)"
    b_counts: Dict[str, int] = {}
    for e in b:
        b_counts[e.status] = b_counts.get(e.status, 0) + 1
    lines.append(
        "archive replace"
        + verb
        + ": "
        + ", ".join(f"{counts.get(s, 0)} {s}" for s in (WOULD_REPLACE, REPLACED, REFUSED, FAILED))
        + f"; {len(b)} group B ("
        + ", ".join(
            f"{b_counts.get(s, 0)} {s}"
            for s in (STALE_LOCAL, REMOVED, REFUSED, FAILED, REPORT_ONLY)
        )
        + ")"
    )
    if not remove_stale:
        stale = [e for e in b if e.status == STALE_LOCAL]
        lines.append(
            f"--remove-stale would remove {len(stale)} stale local file(s), freeing "
            f"{sum(e.local_size for e in stale)} bytes"
        )
    return "\n".join(lines)
