"""Backed-up, receipted, undoable artifact rewrites for migrations that change whole files.

One pattern, shared so each migration does not grow its own copy: before a file is replaced it is
copied, as it was, under ``.podcast_scraper/upgrade-backups/<tag>/<relpath>``; every write appends
a receipt ``{relpath, sha_before, sha_after}`` to a corpus-root JSONL whose first line for a run is
a ``header`` (anything the migration must remember, e.g. a frozen set); ``undo`` restores a file
only while it is still exactly what the migration wrote. Ownership follows the corpus root
(``ownership.match_corpus_owner``).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..workflow.transcript_writes import is_transcript_name
from .ownership import created_dirs, match_corpus_owner
from .role_ledger import file_sha


def dump_json(payload: Any) -> str:
    """Serialise a corpus artifact the way the pipeline writes it — indented, newline-ended.

    `ensure_ascii=False` and the trailing newline are not cosmetic: a migration rewrites
    files the pipeline also writes, and a different encoding or a missing final newline
    would make every migrated file differ from its own regenerated form.
    """
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def backup_dir(root: Path, tag: str) -> Path:
    """Where a migration tagged *tag* keeps the pre-write copies of the files it replaced.

    Inside the corpus rather than beside it, so a restored or copied corpus carries its
    own undo history with it; per-tag, so two migrations cannot overwrite each other's
    backup of the same file.
    """
    return Path(root) / ".podcast_scraper" / "upgrade-backups" / tag


def keep_backup(path: Path, backup: Path, sha_before: str) -> Optional[Path]:
    """Back up *path*'s current bytes before it is replaced; return the backup written, if any.

    The first backup keeps its plain path (earlier migrations read ``upgrade-backups/<tag>/<rel>``
    as the original). A later run whose before-state differs, because something else rewrote the
    file in between, keeps that state as ``<backup>.<sha_before>``: undo restores the receipt's
    before-state, and with the first backup only it lost the change made in between.
    """
    backup.parent.mkdir(parents=True, exist_ok=True)
    if not backup.exists():
        _copy_whole(path, backup)
        return backup
    if not sha_before or file_sha(backup) == sha_before:
        return None
    alt = backup.with_name(f"{backup.name}.{sha_before}")
    if alt.is_file() and file_sha(alt) == sha_before:
        return None
    # Absent, or not the state its name says (a copy cut off before copies were atomic).
    _copy_whole(path, alt)
    return alt


def _copy_whole(src: Path, dst: Path) -> None:
    """Copy *src* to *dst* so that *dst* holds all of it or does not exist: a copy cut off midway
    (a killed run, a full disk) left a truncated backup that every later run trusted (Review 1,
    2026-11-04). The copy is flushed to disk before the rename; the directory entry is not, so a
    power cut right after can still lose the rename (the next run then makes the backup again)."""
    part = dst.with_name(dst.name + ".part")
    try:
        shutil.copyfile(src, part)
        with open(part, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)


def backup_holding(backup: Path, sha: str) -> Optional[Path]:
    """The backup of this file whose bytes have sha256 *sha*, or ``None``."""
    for cand in (backup, backup.with_name(f"{backup.name}.{sha}")):
        if cand.is_file() and file_sha(cand) == sha:
            return cand
    return None


def write_with_backup(root: Path, tag: str, path: Path, payload: Any) -> Dict[str, str]:
    """Back up *path*, replace it atomically with *payload*, return its receipt."""
    root = Path(root)
    rel = str(path.relative_to(root))
    backup = backup_dir(root, tag) / rel
    sha_before = file_sha(path)
    kept = keep_backup(path, backup, sha_before)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(dump_json(payload), encoding="utf-8")
    os.replace(tmp, path)
    written = [p for p in (backup, kept) if p is not None]
    match_corpus_owner(root, [path, *written, *created_dirs(backup.parent, root)])
    return {"relpath": rel, "sha_before": sha_before, "sha_after": file_sha(path)}


def append_receipts(
    root: Path, receipts_file: str, header: Dict[str, Any], receipts: List[Dict[str, str]]
) -> None:
    """Append one run's header + receipts (no-op when nothing was written)."""
    if not receipts:
        return
    path = Path(root) / receipts_file
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "header", **header}, ensure_ascii=False) + "\n")
        for row in receipts:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    match_corpus_owner(Path(root), [path])


def read_receipts(root: Path, receipts_file: str) -> Tuple[Dict[str, Any], List[dict]]:
    """``(last header, every receipt row)``."""
    header: Dict[str, Any] = {}
    rows: List[dict] = []
    try:
        lines = (Path(root) / receipts_file).read_text(encoding="utf-8").splitlines()
    except OSError:
        return header, rows
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("kind") == "header":
            header = row
        else:
            rows.append(row)
    return header, rows


def undo_from_receipts(
    root: Path, receipts_file: str, tag: str, migration_id: str
) -> Tuple[int, List[str]]:
    """Restore each written file still as the migration left it. ``(restored, refused)``.

    A receipts file can hold several runs (apply, undo, apply again). Each file is judged by its
    LAST receipt only, and a file that already holds that receipt's before-state counts as restored:
    replaying an earlier run's receipt over a file a later undo restored reported it "changed" (245
    false refusals after apply, undo, apply on one corpus, 2026-10-18). A file in neither state, the
    migration's output nor its input, is still refused: something else changed it.
    """
    root = Path(root)
    _header, rows = read_receipts(root, receipts_file)
    last: Dict[str, Dict[str, str]] = {}
    for row in rows:
        last[row["relpath"]] = row
    restored, refused = 0, []
    for row in last.values():
        target = root / row["relpath"]
        if is_transcript_name(target.name):
            # Over rows a transcript restored here would bypass the register and never reach the
            # rows; before the cut-over the files are the corpus. Imported here: the db package
            # loads sqlalchemy, which no other undo needs.
            from ..db.settings import corpus_served_from_rows

            if corpus_served_from_rows():
                refused.append(f"{row['relpath']}: a transcript file; not restored by a file undo")
                continue
        backup = backup_dir(root, tag) / row["relpath"]
        current = file_sha(target)
        if row.get("sha_before") and current == row["sha_before"]:
            restored += 1
            continue
        if current != row["sha_after"]:
            refused.append(f"{row['relpath']}: changed since the migration wrote it")
            continue
        source = backup_holding(backup, row["sha_before"]) if row.get("sha_before") else backup
        if source is None or not source.is_file():
            refused.append(f"{row['relpath']}: no backup of the state the migration replaced")
            continue
        tmp = target.with_name(target.name + ".tmp")
        shutil.copyfile(source, tmp)
        os.replace(tmp, target)
        match_corpus_owner(root, [target])
        restored += 1
    if restored:
        try:
            from .state import FilesystemStateStore

            FilesystemStateStore(root).record_reverted(migration_id)
        except Exception:  # noqa: BLE001 — the files are restored; never undo the undo
            pass
    return restored, refused
