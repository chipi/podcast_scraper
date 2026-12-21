"""0077 — a summary for the served items whose stored reply did not parse.

The summarization reply of 15 items was refused by the parser (a bullet without its closing quote, a
complete object followed by more text, a raw newline before a closing quote). Nine of them hold a
summary from another source and are left alone. Six served items hold none: one podcast episode and
five news articles. ``parse_summary_reply`` now parses all six (14bb34223); this migration writes
what it gives.

Evidence: the replies the model gave, stored in Langfuse, copied once by
:func:`make_reply_snapshot`: for each item, the latest reply, kept only when the item is served, its
row holds no summary key and the parse is valid with bullets. One file per item and a
``manifest.json`` with each file's natural id, trace id and sha256. The migration
(``upgrade run --database --reply-snapshot DIR``) reads only that copy, refuses a file whose hash
differs from the manifest, and calls no network and no model. ``upgrade reply-snapshot`` makes
0068's snapshot, so this one is made by this module, as ``corpus_ro``:
``python -m podcast_scraper.upgrade.migrations.m0077_summaries_from_unparsed_replies --replies FILE
--out DIR`` (:func:`main`; prod's image carries ``src`` only).

What it writes: ``type_attrs`` of each item, set to its old keys plus the summary keys the product's
own builders give for the parse (0068's ``row_keys``; a key with no value is absent). A row that
holds any summary key is never overwritten: one equal to the new keys is counted (``already_new``),
any other refuses the whole run before any write, naming it. Nothing else changes. ``verify_rows``
checks it; undo restores the receipts. The search index is not written here: its summary rows come
from the next incremental index build. Record:
``docs/wip/changes/0077_summaries_from_unparsed_replies.md``.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.engine import Connection, Engine

from ...db.engines import corpus_ro_engine
from ...db.schema import content_items
from ..rows import RowContext, RowMigration, RowResult, RowsRefused
from .m0068_summaries_from_stored_replies import (
    _file_name,
    _row,
    _started,
    new_summary,
    NEWS,
    PODCAST,
    row_keys,
)

MIGRATION_ID = "0077_summaries_from_unparsed_replies"
MANIFEST = "manifest.json"

#: Every ``type_attrs`` key a summary is stored under: a podcast's four and a news article's one.
SUMMARY_KEYS = frozenset(
    {"summary_title", "summary_bullets", "summary_text", "summary_short", "summary"}
)

_COUNTS = ("items", "written", "already_new", "podcast_written", "news_written")


def _held(attrs: Dict[str, Any]) -> List[str]:
    return sorted(k for k in attrs if k in SUMMARY_KEYS)


def _why_not(content_type: str, reply: str) -> Optional[str]:
    """Why the reply gives no summary to write, ``None`` when it gives one."""
    block = new_summary(reply)
    if block["schema_status"] != "valid":
        return "parse not valid"
    return None


def make_reply_snapshot(engine: Engine, replies_jsonl: Path, out_dir: Path) -> Dict[str, Any]:
    """Keep, for each item the replies name, the latest reply when the item is served, its row holds
    no summary key and the reply parses valid with bullets; write each into ``out_dir`` (mode 0700,
    files 0600) with the manifest, which says why each other item was left out and holds the sha256
    of the replies bytes it parsed; returns it.

    ``replies_jsonl`` holds one Langfuse generation per line: ``episode`` (the item's natural id),
    ``trace_id``, ``start`` and ``content`` (the reply)."""
    raw = replies_jsonl.read_bytes()
    latest: Dict[str, Dict[str, Any]] = {}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        key = str(entry["episode"])
        if key not in latest or _started(entry["start"]) > _started(latest[key]["start"]):
            latest[key] = entry
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    items: Dict[str, Dict[str, Any]] = {}
    omitted: Dict[str, str] = {}
    with engine.connect() as conn:
        served = {
            str(r[0]): int(r[1]) > 0
            for r in conn.execute(select(content_items.c.natural_id, content_items.c.served))
        }
        for natural_id, entry in sorted(latest.items()):
            row = _row(conn, natural_id)
            if row is None:
                omitted[natural_id] = "no row"
                continue
            _item_id, content_type, attrs = row
            reason: Optional[str]
            if _held(attrs):
                reason = "row holds a summary"
            elif not served[natural_id]:
                reason = "not served"
            else:
                reason = _why_not(content_type, entry["content"])
            if reason is not None:
                omitted[natural_id] = reason
                continue
            body = entry["content"].encode("utf-8")
            name = _file_name(natural_id)
            path = out_dir / name
            path.write_bytes(body)
            os.chmod(path, 0o600)
            items[natural_id] = {
                "file": name,
                "sha256": hashlib.sha256(body).hexdigest(),
                "trace_id": entry["trace_id"],
                "start": entry["start"],
                "content_type": content_type,
            }
    manifest = {
        "migration": MIGRATION_ID,
        "items": items,
        "omitted": omitted,
        "replies_sha256": hashlib.sha256(raw).hexdigest(),
    }
    target = out_dir / MANIFEST
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True), "utf-8")
    os.chmod(target, 0o600)
    return manifest


def _read_snapshot(path: str) -> Tuple[Path, Dict[str, Dict[str, Any]]]:
    root = Path(path)
    try:
        manifest = json.loads((root / MANIFEST).read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise RowsRefused(f"{MIGRATION_ID}: {root / MANIFEST} unreadable: {exc}") from exc
    entries = manifest.get("items") if isinstance(manifest, dict) else None
    if manifest.get("migration") != MIGRATION_ID or not isinstance(entries, dict):
        raise RowsRefused(f"{MIGRATION_ID}: {root / MANIFEST} is not this migration's snapshot")
    listed = set()
    for natural_id, entry in sorted(entries.items()):
        name = str(entry.get("file") or "")
        if not name or Path(name).name != name:
            raise RowsRefused(
                f"{MIGRATION_ID}: {natural_id} names no file in the snapshot ({name!r})"
            )
        listed.add(name)
        try:
            body = (root / name).read_bytes()
        except OSError as exc:
            raise RowsRefused(f"{MIGRATION_ID}: {name} ({natural_id}) is missing: {exc}") from exc
        if hashlib.sha256(body).hexdigest() != entry.get("sha256"):
            raise RowsRefused(f"{MIGRATION_ID}: {name} ({natural_id}) changed since read")
    extra = sorted(p.name for p in root.glob("*.txt") if p.name not in listed)
    if extra:
        raise RowsRefused(f"{MIGRATION_ID}: {extra} in {root} are not in the manifest")
    return root, entries


@dataclass
class _Expected:
    new: Dict[str, Any]
    others: str


def _others(attrs: Dict[str, Any]) -> str:
    return json.dumps(
        {k: v for k, v in attrs.items() if k not in SUMMARY_KEYS}, sort_keys=True, default=str
    )


class SummariesFromUnparsedRepliesMigration(RowMigration):
    """0077: a summary for the served items whose stored reply the parser used to refuse."""

    id = MIGRATION_ID
    # Registered at the lock, after 0076.
    to_version = "2.8.27"
    description = "Write a summary, from the stored reply, for served items that hold none"

    def __init__(self) -> None:
        self._expected: Dict[int, _Expected] = {}

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Write the summary keys the replies give (``ctx.options["reply_snapshot"]``; refused
        without it), after checking every row."""
        path = ctx.options.get("reply_snapshot")
        if not path:
            raise RowsRefused(f"{self.id}: give the reply snapshot with --reply-snapshot DIR")
        root, entries = _read_snapshot(str(path))
        self._expected = {}
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        problems: List[str] = []
        todo: List[Tuple[int, str, Dict[str, Any], Dict[str, Any]]] = []
        for natural_id, entry in sorted(entries.items()):
            counts["items"] += 1
            row = _row(ctx.conn, natural_id)
            if row is None:
                problems.append(f"{natural_id}: no row")
                continue
            item_id, content_type, attrs = row
            if content_type != entry.get("content_type"):
                problems.append(
                    f"{natural_id}: row is {content_type}, "
                    f"the manifest says {entry.get('content_type')}"
                )
                continue
            reply = (root / entry["file"]).read_text("utf-8")
            why = _why_not(content_type, reply)
            if why is not None:
                problems.append(f"{natural_id}: the reply gives no summary ({why})")
                continue
            new = row_keys(content_type, new_summary(reply))
            held = _held(attrs)
            if not held:
                todo.append((item_id, content_type, attrs, new))
            elif held == sorted(new) and all(attrs[k] == new[k] for k in new):
                counts["already_new"] += 1
            else:
                problems.append(f"{natural_id}: the row holds other summary keys {held}")
        if problems:
            raise RowsRefused(
                f"{self.id}: {len(problems)} item(s) refused, nothing written: "
                + "; ".join(problems)
            )
        for item_id, content_type, attrs, new in todo:
            ctx.rows.update("content_items", {"item_id": item_id}, {"type_attrs": {**attrs, **new}})
            self._expected[item_id] = _Expected(new, _others(attrs))
            counts["written"] += 1
            counts["podcast_written" if content_type == PODCAST else "news_written"] += 1
        return RowResult(
            message=(
                f"{counts['written']} summary row(s) written, {counts['already_new']} already "
                f"whole, from {root}"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: each written row holds exactly the written summary keys,
        and every other key is as it was before."""
        bad: List[int] = []
        for item_id, exp in sorted(self._expected.items()):
            attrs = conn.execute(
                select(content_items.c.type_attrs).where(content_items.c.item_id == item_id)
            ).scalar_one()
            attrs = dict(attrs or {})
            if {k: attrs[k] for k in _held(attrs)} != exp.new or _others(attrs) != exp.others:
                bad.append(item_id)
        if bad:
            return False, f"{len(bad)} row(s) not as written (e.g. {bad[:3]})"
        return True, f"{len(self._expected)} row(s) hold the written summary, other keys unchanged"


def main(argv: Optional[List[str]] = None) -> int:
    """Make the snapshot as ``corpus_ro`` and print what it kept, by id, and the reasons for the
    rest, with the reply file's sha256; no reply text."""
    parser = argparse.ArgumentParser(prog=f"python -m {__name__}", description=main.__doc__)
    parser.add_argument("--replies", required=True, type=Path, help="the Langfuse replies, jsonl")
    parser.add_argument("--out", required=True, type=Path, help="the snapshot directory to write")
    args = parser.parse_args(argv)
    engine = corpus_ro_engine()
    manifest = make_reply_snapshot(engine, args.replies, args.out)
    report = {
        "migration": MIGRATION_ID,
        "replies_sha256": manifest["replies_sha256"],
        "out": str(args.out),
        "kept": sorted(manifest["items"]),
        "omitted_by_reason": dict(
            sorted(collections.Counter(manifest["omitted"].values()).items())
        ),
    }
    print(json.dumps(report, indent=1))
    return 0


__all__ = [
    "NEWS",
    "PODCAST",
    "SummariesFromUnparsedRepliesMigration",
    "main",
    "make_reply_snapshot",
]


if __name__ == "__main__":
    sys.exit(main())
