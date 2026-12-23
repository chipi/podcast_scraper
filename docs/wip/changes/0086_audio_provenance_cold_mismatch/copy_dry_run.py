"""0086 on a copy of a provenance file: apply to the copy, check the record's pass criteria, undo
the copy. The source file is only read; cold is only asked for sizes.

    python copy_dry_run.py --provenance <corpus>/.podcast_scraper/audio-archive-provenance.jsonl \\
        --work <empty dir> --rclone-remote NAME [--base-path PATH]

Pass criteria (exit 0 only if all hold): exactly the listed rows change, each gaining only
``cold_bytes`` (equal to the listed size) and ``mismatch: true``; every other line is
byte-identical; the line count and order are unchanged; verify passes; the undo restores the copy
byte for byte; the source file's sha256 is the same before and after.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

from podcast_scraper.upgrade.migration import MigrationContext
from podcast_scraper.upgrade.migrations import m0086_audio_provenance_cold_mismatch as m
from podcast_scraper.utils.storage_backend import RcloneStorageBackend


class SizesOnly:
    """The backend with every call but ``size`` refused, so the run cannot write to cold."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls = 0

    def size(self, rel_key: str) -> Optional[int]:
        self.calls += 1
        result: Optional[int] = self._inner.size(rel_key)
        return result

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"copy dry run: backend.{name} is not allowed (sizes only)")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provenance", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--rclone-remote", required=True)
    ap.add_argument("--base-path", default="")
    a = ap.parse_args()
    if a.work.exists() and any(a.work.iterdir()):
        print(f"FAIL --work {a.work} is not empty")
        return 2
    src_sha = sha(a.provenance)
    copy = a.work / m.PROVENANCE_REL
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.provenance, copy)
    before = copy.read_bytes()
    backend = SizesOnly(RcloneStorageBackend(remote=a.rclone_remote, base_path=a.base_path))
    mig = m.AudioProvenanceColdMismatchMigration()
    opts = {"backend": backend}
    print(mig.plan(MigrationContext(a.work, dry_run=True, options=opts)))
    result = mig.apply(MigrationContext(a.work, options=opts))
    print("apply:", result.message)
    entries = {e["key"]: e for e in m.load_list()}
    old_lines, new_lines = before.split(b"\n"), copy.read_bytes().split(b"\n")
    bad = []
    if len(old_lines) != len(new_lines):
        bad.append(f"line count {len(old_lines)} -> {len(new_lines)}")
    changed = [i for i, (o, n) in enumerate(zip(old_lines, new_lines)) if o != n]
    marked = set()
    for i in changed:
        old, new = json.loads(old_lines[i]), json.loads(new_lines[i])
        key = old.get("rel_key")
        extra = {k: new[k] for k in new if k not in old}
        same = all(new.get(k) == v for k, v in old.items())
        want = {"cold_bytes": entries.get(key, {}).get("cold_bytes_expected"), "mismatch": True}
        if key not in entries or not same or extra != want:
            bad.append(f"line {i + 1} ({key}): changed beyond the two fields: {sorted(extra)}")
        else:
            marked.add(key)
        print(
            f"line {i + 1}: {key} bytes={old.get('bytes')} +cold_bytes={extra.get('cold_bytes')}"
            f" +mismatch={extra.get('mismatch')}"
        )
    missing = sorted(set(entries) - marked)
    if missing:
        bad.append(f"{len(missing)} listed row(s) not marked: {missing}")
    print(
        f"lines {len(old_lines)}; changed {len(changed)}; untouched byte-identical "
        f"{len(old_lines) - len(changed)}; listed {len(entries)}; cold size reads {backend.calls}"
    )
    ok, why = mig.verify(MigrationContext(a.work, options=opts))
    print("verify:", ok, why)
    if not ok:
        bad.append(f"verify: {why}")
    m.undo(a.work)
    if copy.read_bytes() != before:
        bad.append("undo did not restore the copy byte for byte")
    else:
        print("undo: copy restored byte for byte")
    if sha(a.provenance) != src_sha:
        bad.append("the source file changed")
    else:
        print("source sha256 unchanged:", src_sha)
    for b in bad:
        print("FAIL", b)
    print("COPY DRY RUN:", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
