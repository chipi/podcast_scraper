"""0068 — the summaries the reply sanitiser cut, rebuilt from each item's own stored reply.

Until 335212d0b the pipeline ran ``sanitize_summary`` over the raw JSON reply before parsing it.
Its Transcript and Newsletter patterns (``\\bTranscript\\b[^.]*\\.?``) deleted from the word to the
next period, inside the bullet strings: a podcast kept bullets cut to "A fabricated" or "The", a
news article a cut summary string, and where the cut broke the JSON a news article stored the raw
sanitised reply. The cause is fixed (``parse_summary_reply`` parses the reply untouched); the rows
it had already written are what this migration repairs.

Evidence: the summarization replies the model gave, stored in Langfuse, copied once by
:func:`make_reply_snapshot` (``upgrade reply-snapshot --replies FILE --out DIR``): one file per item
whose row shows the cut, and a ``manifest.json`` with each file's natural id, trace id and sha256.
The migration (``upgrade run --database --reply-snapshot DIR``) reads only that copy, refuses a file
whose hash differs from the manifest, and calls no network and no model.

The guard: this module keeps a frozen copy of the old sanitiser, used only to recognise what the
bug produced. Per item, the row must equal the old path's output on every summary key it holds
(podcast: ``summary_title``, ``summary_bullets``, ``summary_text``, ``summary_short``; news:
``summary``), or the new path's (already done, counted and not written). A row equal to neither
refuses the whole run, naming every such item, before any write.

What it writes: those keys the row holds, set to the new path's values from
``parse_summary_reply`` on the same reply; every other key of ``type_attrs`` is kept
(``verify_rows`` checks it). Undo restores the receipts. Record:
``docs/wip/changes/0068_summaries_from_stored_replies.md``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.engine import Connection, Engine

from ...db.schema import content_items
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0068_summaries_from_stored_replies"
MANIFEST = "manifest.json"
PODCAST = "podcast_episode"
NEWS = "news_article"

# bbafb89c0's ``preprocessing/core.py``, frozen: these two definitions recognise what the bug
# produced and are never to clean text. ``test_m0068_frozen_old_path.py`` pins each one's hash.
POST_SUMMARY_SANITIZATION_PATTERNS = [
    # Page furniture that may leak into summaries
    r"\bContinue Reading\b[^.]*\.?",
    r"\bContinue Reading Below\b[^.]*\.?",
    r"\bRead more\b[^.]*\.?",
    r"\bRead more about\b[^.]*\.?",
    r"\bMore from\b[^.]*\.?",
    r"\bAdvertisement\b[^.]*\.?",
    r"\bSponsored content\b[^.]*\.?",
    r"\bSign up for\b[^.]*\.?",
    r"\bSubscribe to\b[^.]*\.?",
    r"\bNewsletter\b[^.]*\.?",
    r"\bTranscript\b[^.]*\.?",
    # Patterns that create weird token adjacency (e.g., "BelowWalsh", "BelowIt")
    r"\bBelow[A-Z][a-z]+\b",  # "Below" + capitalized word (likely artifact)
    r"\bBelow\s+[A-Z][a-z]+\b",  # "Below " + capitalized word
]


def sanitize_summary(text: str) -> str:
    """Remove page furniture and artifacts from generated summaries.

    This function removes patterns that may appear in summaries even after
    transcript cleaning, such as:
    - Page furniture ("Continue Reading", "Read more", etc.)
    - Artifacts from chunk joins (e.g., "BelowWalsh", "BelowIt")
    - Advertisement/sponsor text

    Args:
        text: Summary text to sanitize

    Returns:
        Sanitized summary text with patterns removed

    Examples:
        >>> sanitize_summary("Summary text. Continue Reading BelowWalsh")
        'Summary text.'
        >>> sanitize_summary("Content. Read more about this topic.")
        'Content.'
    """
    if not text:
        return text

    cleaned = text
    for pattern in POST_SUMMARY_SANITIZATION_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    # Line breaks are kept: a reply with one bullet per line parses into bullets only while
    # they are there. Spaces inside a line collapse; three or more breaks become a paragraph.
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[^\S\n]+", " ", cleaned)
    cleaned = re.sub(r" ?\n ?", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"\.[^\S\n]*\.+", ".", cleaned)  # Multiple periods -> single period
    cleaned = re.sub(r"[^\S\n]+\.", ".", cleaned)  # Space before period -> period
    cleaned = cleaned.strip()

    return cleaned


def _failed_block(text: str) -> Dict[str, Any]:
    return _block(None, [], "invalid", text)


def _block(
    title: Optional[str], bullets: List[str], status: str, raw_text: Optional[str]
) -> Dict[str, Any]:
    from ...workflow.metadata_generation import SummaryMetadata

    return SummaryMetadata(
        generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        title=title,
        bullets=bullets,
        schema_status=status,  # type: ignore[arg-type]
        raw_text=raw_text,
    ).model_dump(
        mode="json", include={"title", "bullets", "raw_text", "schema_status", "short_summary"}
    )


def _stored_block(result: Any, parsed_text: str) -> Dict[str, Any]:
    """The summary block the pipeline builds from a parse (``metadata_generation.py``): a parse that
    gave no schema stores the text the parser was given as ``raw_text``, with no bullets."""
    schema = result.schema
    if schema is None:
        return _failed_block(parsed_text)
    return _block(
        schema.title,
        list(schema.bullets),
        schema.status,
        schema.raw_text if schema.status != "valid" else None,
    )


def old_summary(reply: str) -> Dict[str, Any]:
    """The summary block the pipeline stored from ``reply`` before 335212d0b."""
    from ...schemas.summary_schema import parse_summary_output

    cleaned = sanitize_summary(reply)
    return _stored_block(parse_summary_output(cleaned, None), cleaned)


def new_summary(reply: str) -> Dict[str, Any]:
    """The summary block the pipeline stores from ``reply`` now."""
    from ...workflow.metadata_generation import parse_summary_reply

    return _stored_block(parse_summary_reply(reply, None), reply)


def row_keys(content_type: str, block: Dict[str, Any]) -> Dict[str, Any]:
    """The ``type_attrs`` keys a row of ``content_type`` holds for a summary block, by the product's
    own builders; a key with no value is absent, as in the row."""
    from ...db.corpus_rows import _summary_short
    from ...news.document import _summary_text
    from ...server.corpus_catalog import _summary_body_text, _summary_fields

    doc: Dict[str, Any] = {"summary": block}
    if content_type == NEWS:
        keys: Dict[str, Any] = {"summary": _summary_text(doc)}
    else:
        title, bullets = _summary_fields(doc)
        keys = {
            "summary_title": title,
            "summary_bullets": bullets or None,
            "summary_text": _summary_body_text(doc),
            "summary_short": _summary_short(doc),
        }
    return {k: v for k, v in keys.items() if v is not None}


def _file_name(natural_id: str) -> str:
    return hashlib.sha256(natural_id.encode("utf-8")).hexdigest()[:24] + ".txt"


def _started(value: str) -> datetime:
    when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _view(keys: Dict[str, Any], held: List[str]) -> Dict[str, Any]:
    return {k: keys.get(k) for k in held}


def _state(
    content_type: str, attrs: Dict[str, Any], reply: str
) -> Tuple[str, List[str], Dict[str, Any], Dict[str, Any]]:
    """``"new"``, ``"old"`` or ``"neither"`` for what the row holds, with the held keys and the two
    paths' values for them; ``"equal"`` when the two paths agree on those keys."""
    old = row_keys(content_type, old_summary(reply))
    new = row_keys(content_type, new_summary(reply))
    held = [k for k in old if k in attrs]
    have, old_v, new_v = _view(attrs, held), _view(old, held), _view(new, held)
    if old_v == new_v:
        return "equal", held, old_v, new_v
    if have == new_v:
        return "new", held, old_v, new_v
    if have == old_v:
        return "old", held, old_v, new_v
    return "neither", held, old_v, new_v


def _row(conn: Connection, natural_id: str) -> Optional[Tuple[int, str, Dict[str, Any]]]:
    got = conn.execute(
        select(
            content_items.c.item_id, content_items.c.content_type, content_items.c.type_attrs
        ).where(content_items.c.natural_id == natural_id)
    ).first()
    if got is None:
        return None
    return int(got[0]), str(got[1]), dict(got[2] or {})


def make_reply_snapshot(engine: Engine, replies_jsonl: Path, out_dir: Path) -> Dict[str, Any]:
    """Keep, for each item the replies name, the latest reply whose item's row shows the old path's
    output; write each into ``out_dir`` (mode 0700, files 0600) with the manifest; returns it.

    ``replies_jsonl`` holds one Langfuse generation per line: ``episode`` (the item's natural id),
    ``trace_id``, ``start`` and ``content`` (the reply)."""
    latest: Dict[str, Dict[str, Any]] = {}
    for line in replies_jsonl.read_text("utf-8").splitlines():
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
        for natural_id, entry in sorted(latest.items()):
            row = _row(conn, natural_id)
            if row is None:
                omitted[natural_id] = "no row"
                continue
            _item_id, content_type, attrs = row
            state, _held, _old, _new = _state(content_type, attrs, entry["content"])
            if state == "equal":
                omitted[natural_id] = "paths equal"
            elif state == "new":
                omitted[natural_id] = "already new"
            elif state == "neither":
                omitted[natural_id] = "row equals neither path"
            else:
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
    manifest = {"migration": MIGRATION_ID, "items": items, "omitted": omitted}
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


def _others(attrs: Dict[str, Any], held: List[str]) -> str:
    return json.dumps(
        {k: v for k, v in attrs.items() if k not in held}, sort_keys=True, default=str
    )


_COUNTS = (
    "items",
    "written",
    "already_new",
    "podcast_written",
    "news_written",
    "summary_title_changed",
    "summary_bullets_changed",
    "summary_text_changed",
    "summary_short_changed",
    "summary_changed",
)


class SummariesFromStoredRepliesMigration(RowMigration):
    """0068: summaries the old reply sanitiser cut, from each item's stored reply."""

    id = MIGRATION_ID
    # One above 0063's 2.8.13; 0064 to 0067 are others' or retired (0067 was withdrawn undeployed).
    to_version = "2.8.18"
    description = "Rebuild summaries the reply sanitiser cut, from each item's stored reply"

    def __init__(self) -> None:
        self._expected: Dict[int, _Expected] = {}

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Write the summary keys the replies give (``ctx.options["reply_snapshot"]``; refused
        without it), after checking every row against both paths."""
        path = ctx.options.get("reply_snapshot")
        if not path:
            raise RowsRefused(f"{self.id}: give the reply snapshot with --reply-snapshot DIR")
        root, entries = _read_snapshot(str(path))
        self._expected = {}
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        problems: List[str] = []
        todo: List[Tuple[int, str, Dict[str, Any], List[str], Dict[str, Any], Dict[str, Any]]] = []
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
            state, held, old_v, new_v = _state(content_type, attrs, reply)
            if state in ("equal", "new"):
                counts["already_new"] += 1
            elif state == "old":
                todo.append((item_id, content_type, attrs, held, old_v, new_v))
            else:
                problems.append(f"{natural_id}: the row equals neither the old nor the new output")
        if problems:
            raise RowsRefused(
                f"{self.id}: {len(problems)} item(s) refused, nothing written: "
                + "; ".join(problems)
            )
        for item_id, content_type, attrs, held, old_v, new_v in todo:
            values = {k: v for k, v in attrs.items() if k not in held}
            values.update({k: v for k, v in new_v.items() if v is not None})
            ctx.rows.update("content_items", {"item_id": item_id}, {"type_attrs": values})
            self._expected[item_id] = _Expected(new_v, _others(attrs, held))
            counts["written"] += 1
            counts["podcast_written" if content_type == PODCAST else "news_written"] += 1
            for key in held:
                if old_v[key] != new_v[key]:
                    counts[f"{key}_changed"] += 1
        return RowResult(
            message=(
                f"{counts['written']} summary row(s) rebuilt, {counts['already_new']} already "
                f"whole, from {root}"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: each written row holds the new values on the keys it held,
        and every other key is as it was before."""
        bad: List[int] = []
        for item_id, exp in sorted(self._expected.items()):
            attrs = conn.execute(
                select(content_items.c.type_attrs).where(content_items.c.item_id == item_id)
            ).scalar_one()
            attrs = dict(attrs or {})
            held = list(exp.new)
            if _view(attrs, held) != exp.new or _others(attrs, held) != exp.others:
                bad.append(item_id)
        if bad:
            return False, f"{len(bad)} row(s) not as written (e.g. {bad[:3]})"
        return True, f"{len(self._expected)} row(s) hold the whole summary, other keys unchanged"
