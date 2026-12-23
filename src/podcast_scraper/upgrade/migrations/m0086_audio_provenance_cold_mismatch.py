"""0086 — 19 audio-archive provenance rows that record bytes the cold object does not hold are
marked (batch 4, item 76).

An 08-25 ``archive backfill`` harvested local audio through the upload's existence dedupe: cold
already held an earlier download under the guid's key, the harvest wrote nothing, and the run still
appended a ``backfill_harvest_local`` row in ``.podcast_scraper/audio-archive-provenance.jsonl``
with ``bytes`` of the local file and ``byte_identical_to_transcribed_audio: true``. Cold holds other
bytes, and no local copy is left, so the row's claim cannot be made true; it is marked.

The selection is a measured list (``upgrade/lists/0086_audio_provenance_cold_mismatch.json``: the
cold key, the row's ``bytes``, and the cold object's size on prod on 2026-12-23). Per entry, every
check run for every entry before the first write; any failure refuses the whole run and names the
entry and why:

1. the provenance file exists and has exactly one ``backfill_harvest_local`` row for the key;
2. that row's ``bytes`` is the listed ``row_bytes`` (the row is the one the list was measured on);
3. cold's size, read through the backend at run time (``ctx.options["backend"]``), is known;
4. it is the listed ``cold_bytes_expected`` (cold has not changed since the audit);
5. it is not the row's ``bytes`` (a row cold agrees with is not a mismatch);
6. the list is not empty and names no key twice.

The write: the row gains ``cold_bytes`` (cold's size) and ``mismatch: true``; no row is deleted and
no other line of the file changes. The file is backed up under
``.podcast_scraper/upgrade-backups/0086/`` and a receipt ``{relpath, sha_before, sha_after}`` is
appended to ``audio_provenance_cold_mismatch.jsonl``, so ``undo`` restores the file byte for byte
while it is still as this migration left it. A row already marked with the same ``cold_bytes`` is
left as it is, so a second apply writes nothing.

NOT REGISTERED in ``registry.py``: the registration and its number are the migration owners'
decision. Run it by hand with ``MigrationContext(corpus_root, options={"backend": <backend>})``.
Record: ``docs/wip/changes/0086_audio_provenance_cold_mismatch.md``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..file_rewrite import append_receipts, backup_dir, keep_backup, undo_from_receipts
from ..migration import Migration, MigrationContext, MigrationResult
from ..ownership import created_dirs, match_corpus_owner
from ..role_ledger import file_sha

MIGRATION_ID = "0086_audio_provenance_cold_mismatch"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"
RECEIPTS_FILE = "audio_provenance_cold_mismatch.jsonl"
BACKUP_TAG = "0086"
PROVENANCE_REL = ".podcast_scraper/audio-archive-provenance.jsonl"
ORIGIN = "backfill_harvest_local"


class Refused(RuntimeError):
    """The run found something it will not write over; nothing was written."""


Entry = Dict[str, Any]


def load_list(path: Path = LIST_FILE) -> List[Entry]:
    """The shipped entries, validated: a non-empty list of distinct keys, each with integer
    ``row_bytes`` and ``cold_bytes_expected``."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"the list file {path.name} cannot be read: {exc}") from exc
    entries = doc.get("entries") if isinstance(doc, dict) else None
    if not isinstance(entries, list) or not entries:
        raise Refused(f"the list file {path.name} holds no entries; there is nothing to mark")
    seen = set()
    for e in entries:
        ok = (
            isinstance(e, dict)
            and isinstance(e.get("key"), str)
            and e["key"]
            and isinstance(e.get("row_bytes"), int)
            and isinstance(e.get("cold_bytes_expected"), int)
        )
        if not ok:
            raise Refused(f"the list file {path.name} has a malformed entry: {e!r}")
        if e["key"] in seen:
            raise Refused(f"the list file {path.name} names {e['key']} twice")
        seen.add(e["key"])
    return entries


def _read_lines(path: Path) -> List[str]:
    return path.read_bytes().decode("utf-8").split("\n")


def _row(line: str) -> Optional[Dict[str, Any]]:
    try:
        row = json.loads(line)
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


def _harvest_rows(
    rows: List[Tuple[int, Optional[Dict[str, Any]]]], key: str
) -> List[Tuple[int, Dict[str, Any]]]:
    return [
        (i, r)
        for i, r in rows
        if r is not None and r.get("rel_key") == key and r.get("origin") == ORIGIN
    ]


def find_changes(
    root: Path, backend: Any, entries: List[Entry]
) -> Tuple[Dict[int, Dict[str, Any]], List[str]]:
    """``({line index: marked row}, problems)``. A row already marked as it would be is not in
    the first. Pure: reads the file and asks the backend for sizes."""
    path = Path(root) / PROVENANCE_REL
    if not path.is_file():
        return {}, [f"{PROVENANCE_REL} does not exist"]
    rows = [(i, _row(line)) for i, line in enumerate(_read_lines(path))]
    problems: List[str] = []
    changes: Dict[int, Dict[str, Any]] = {}
    for entry in entries:
        key = entry["key"]
        mine = _harvest_rows(rows, key)
        if len(mine) != 1:
            problems.append(f"{key}: {len(mine)} {ORIGIN} rows, expected exactly 1")
            continue
        index, row = mine[0]
        if row.get("bytes") != entry["row_bytes"]:
            problems.append(
                f"{key}: the row's bytes is {row.get('bytes')}, listed {entry['row_bytes']}"
            )
            continue
        try:
            cold = backend.size(key)
        except Exception as exc:  # noqa: BLE001 - an unreadable size refuses, never guesses
            problems.append(f"{key}: cold's size cannot be read ({exc})")
            continue
        if not isinstance(cold, int):
            problems.append(f"{key}: cold's size is unknown")
        elif cold != entry["cold_bytes_expected"]:
            problems.append(
                f"{key}: cold holds {cold} bytes, listed {entry['cold_bytes_expected']}; "
                "cold changed since the audit"
            )
        elif cold == row["bytes"]:
            problems.append(f"{key}: cold's size equals the row's bytes; there is no mismatch")
        elif row.get("mismatch") is True and row.get("cold_bytes") == cold:
            continue
        elif "mismatch" in row or "cold_bytes" in row:
            problems.append(f"{key}: the row already carries a different mismatch mark")
        else:
            changes[index] = {**row, "cold_bytes": cold, "mismatch": True}
    return changes, problems


def _write(root: Path, changes: Dict[int, Dict[str, Any]]) -> Dict[str, str]:
    path = Path(root) / PROVENANCE_REL
    lines = _read_lines(path)
    for index, row in changes.items():
        lines[index] = json.dumps(row, ensure_ascii=False)
    backup = backup_dir(Path(root), BACKUP_TAG) / PROVENANCE_REL
    sha_before = file_sha(path)
    kept = keep_backup(path, backup, sha_before)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes("\n".join(lines).encode("utf-8"))
    os.replace(tmp, path)
    written = [p for p in (backup, kept) if p is not None]
    match_corpus_owner(Path(root), [path, *written, *created_dirs(backup.parent, Path(root))])
    return {"relpath": PROVENANCE_REL, "sha_before": sha_before, "sha_after": file_sha(path)}


def undo(root: Path) -> Tuple[int, List[str]]:
    """Restore the provenance file if it is still as this migration left it. ``(restored,
    refused)``."""
    return undo_from_receipts(Path(root), RECEIPTS_FILE, BACKUP_TAG, MIGRATION_ID)


class AudioProvenanceColdMismatchMigration(Migration):
    """Provenance rows recording bytes cold does not hold carry ``mismatch`` and ``cold_bytes``."""

    id = MIGRATION_ID
    to_version = "2.8.34"
    description = (
        "19 backfill_harvest_local provenance rows whose bytes are not the cold object's get "
        "cold_bytes and mismatch: true; no row is deleted"
    )
    list_file: Path = LIST_FILE

    def _changes(self, ctx: MigrationContext) -> Dict[int, Dict[str, Any]]:
        backend = ctx.options.get("backend")
        if backend is None:
            raise Refused("no backend given: pass the cold archive as options['backend']")
        changes, problems = find_changes(ctx.corpus_root, backend, load_list(self.list_file))
        if problems:
            raise Refused(
                f"{len(problems)} problem(s), nothing written:\n  " + "\n  ".join(problems)
            )
        return changes

    def plan(self, ctx: MigrationContext) -> str:
        """How many rows apply() would mark: a pure read."""
        return f"{self.id}: {len(self._changes(ctx))} row(s) to mark"

    def apply(self, ctx: MigrationContext) -> MigrationResult:
        """Mark the listed rows, backed up and receipted under 0086; a dry run writes nothing."""
        root = Path(ctx.corpus_root)
        changes = self._changes(ctx)
        keys = sorted(row["rel_key"] for row in changes.values())
        if changes and not ctx.dry_run:
            receipt = _write(root, changes)
            append_receipts(root, RECEIPTS_FILE, {"migration": self.id}, [receipt])
        return MigrationResult(
            migration_id=self.id,
            applied=not ctx.dry_run,
            dry_run=ctx.dry_run,
            message=f"{len(changes)} row(s) marked",
            details={"keys": keys},
        )

    def verify(self, ctx: MigrationContext) -> Tuple[bool, str]:
        """Every listed row carries ``mismatch: true`` and a ``cold_bytes`` other than its bytes."""
        path = Path(ctx.corpus_root) / PROVENANCE_REL
        try:
            entries = load_list(self.list_file)
            rows = [(i, _row(line)) for i, line in enumerate(_read_lines(path))]
        except (Refused, OSError) as exc:
            return False, str(exc)
        unmarked = []
        for entry in entries:
            mine = _harvest_rows(rows, entry["key"])
            row = mine[0][1] if len(mine) == 1 else {}
            marked = (
                row.get("mismatch") is True
                and isinstance(row.get("cold_bytes"), int)
                and row["cold_bytes"] != row.get("bytes")
            )
            if not marked:
                unmarked.append(entry["key"])
        if unmarked:
            return False, f"{len(unmarked)} listed row(s) not marked, first {unmarked[0]}"
        return True, f"all {len(entries)} listed rows are marked"
