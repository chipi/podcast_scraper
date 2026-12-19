#!/usr/bin/env python3
"""Read-only: 0082's list (items, ad-free shas, dropped seqs, removed KG pairs) built from rows.

    python scripts/measure/m0082/list_from_rows.py --database-url URL --measured-on rhx \\
        --common /path/to/common/checkout --out /path/outside/the/repo/0082.json

For every served podcast episode with a served raw and a served ad-free transcript document, the
stage hook ``adfree_cut_from_rows`` (the one the apply calls) is handed the raw document's rows, and
an ad-free segment is dropped when no kept raw segment has its ``(start_ms, end_ms, body)``. An item
the cut drops nothing from is not listed. A KG pair is an ``item_nodes`` entity of type person, org
or object, not a host or guest, whose name sits in the dropped text and not in the kept text
(0030's own rule, ``_surgery``, read on rows). The file has the shape of
``upgrade/lists/0082_adfree_cut_on_rows.json``. The database is only read: the session is set
``default_transaction_read_only = on`` and checked. The URL is never printed.

``--common`` loads the extension checkout the way an installed one would be found (its entry-point
shim and its ``src``); without it the hook must already be provided.
"""

from __future__ import annotations

import argparse
import atexit
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.engine import Connection  # noqa: E402

from podcast_scraper import stage_hooks  # noqa: E402
from podcast_scraper.db.settings import normalize_url  # noqa: E402
from podcast_scraper.upgrade.migrations.m0082_adfree_cut_on_rows import (  # noqa: E402
    body_sha256,
    dropped_seqs,
    MIGRATION_ID,
)

NAMED_TYPES = ("person", "org", "object")
SPEAKING_ROLES = ("host", "guest")

_POPULATION = text("""
    SELECT i.item_id, i.natural_id FROM corpus.content_items i
    WHERE i.content_type = 'podcast_episode' AND i.served = 1
    ORDER BY i.natural_id
    """)
_SERVED = text("""
    SELECT d.document_id, d.body_sha256 FROM corpus.documents d
    WHERE d.item_id = :item AND d.kind = 'transcript' AND d.variant = :variant
      AND NOT EXISTS (SELECT 1 FROM corpus.documents s WHERE s.supersedes_id = d.document_id)
    """)
_RAW_ROWS = text(
    "SELECT seq, text, start_ms, end_ms, voice_id, speaker_label FROM corpus.segments"
    " WHERE item_id = :i AND document_id = :d ORDER BY seq"
)
_ADFREE_ROWS = text(
    "SELECT seq, text, start_ms, end_ms, speaker_label FROM corpus.segments"
    " WHERE item_id = :i AND document_id = :d ORDER BY seq"
)
_NODES = text("""
    SELECT e.natural_id, coalesce(n.props->>'name', n.props->>'label', e.label) AS name,
           n.props->>'role' AS role
    FROM corpus.item_nodes n JOIN corpus.entities e USING (entity_id)
    WHERE n.item_id = :i AND e.type = ANY(:types)
    ORDER BY e.natural_id
    """)


def load_common(common: str) -> List[str]:
    """Put the checkout's entry-point shim and ``src`` on ``sys.path`` and load the extensions."""
    root = Path(common).resolve()
    sys.path.insert(0, str(root / "scripts"))
    from run_tests import entry_point_shims

    dest = Path(tempfile.mkdtemp(prefix="list0082-"))
    atexit.register(shutil.rmtree, dest, True)
    for p in [*entry_point_shims([root], dest), root / "src"]:
        sys.path.insert(0, str(p))
    from podcast_scraper.extensions import load_extensions

    return [e.name for e in load_extensions()]


def read_only_connection(url: str) -> Connection:
    """A connection whose transactions are read-only, checked."""
    conn = create_engine(normalize_url(url)).connect()
    conn.execute(text("SET default_transaction_read_only = on"))
    conn.commit()
    if conn.execute(text("SHOW transaction_read_only")).scalar_one() != "on":
        raise RuntimeError("the session is not read-only")
    return conn


def removed_pairs(
    conn: Connection, item: int, natural: str, texts: Sequence[str], dropped: Sequence[int]
) -> List[Tuple[str, str]]:
    """0030's rule: a named, non-speaking entity of the item whose name sits in the dropped text and
    not in the kept text, word-bounded and case-insensitive."""
    gone = set(dropped)
    cut = " ".join(t for n, t in enumerate(texts) if n in gone).lower()
    kept = "".join(t for n, t in enumerate(texts) if n not in gone).lower()
    out: List[Tuple[str, str]] = []
    for row in conn.execute(_NODES, {"i": item, "types": list(NAMED_TYPES)}):
        name = str(row.name or "")
        if not name or row.role in SPEAKING_ROLES:
            continue
        rx = re.compile(r"(?<!\w)" + re.escape(name.lower()) + r"(?!\w)")
        if rx.search(cut) and not rx.search(kept):
            out.append((natural, str(row.natural_id)))
    return out


def build_list(conn: Connection, measured_on: str) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """The list document and the counts of what was read."""
    counts = {
        "served": 0,
        "no_documents": 0,
        "no_cut": 0,
        "unchanged": 0,
        "listed": 0,
        "sha_not_segments": 0,
    }
    items: List[Dict[str, Any]] = []
    pairs: List[Dict[str, str]] = []
    for item, natural in conn.execute(_POPULATION).all():
        counts["served"] += 1
        found = {
            v: conn.execute(_SERVED, {"item": item, "variant": v}).all() for v in ("raw", "adfree")
        }
        if any(len(found[v]) != 1 for v in found):
            counts["no_documents"] += 1
            continue
        raw_doc, (adfree_doc, adfree_sha) = found["raw"][0][0], found["adfree"][0]
        raw_rows = conn.execute(_RAW_ROWS, {"i": item, "d": raw_doc}).all()
        adfree = conn.execute(_ADFREE_ROWS, {"i": item, "d": adfree_doc}).all()
        answer = stage_hooks.adfree_cut_from_rows(raw_rows) if raw_rows and adfree else None
        if answer is None:
            counts["no_cut"] += 1
            continue
        dropped = dropped_seqs(raw_rows, answer[0], adfree)
        if not dropped:
            counts["unchanged"] += 1
            continue
        counts["listed"] += 1
        items.append({"item": natural, "adfree_sha256": adfree_sha, "dropped_seqs": dropped})
        texts = [s.text for s in adfree]
        counts["sha_not_segments"] += body_sha256(texts) != adfree_sha
        pairs += [
            {"item": n, "entity": e} for n, e in removed_pairs(conn, item, natural, texts, dropped)
        ]
    counts["kg_removed"] = len(pairs)
    counts["dropped_segments"] = sum(len(i["dropped_seqs"]) for i in items)
    doc = {
        "migration": MIGRATION_ID,
        "measured_on": measured_on,
        "items": sorted(items, key=lambda i: i["item"]),
        "kg_removed": sorted(pairs, key=lambda p: (p["item"], p["entity"])),
    }
    return doc, counts


def write_list(doc: Dict[str, Any], out: Path) -> None:
    """The list file's own format: indent 1, a final newline."""
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--database-url", required=True, help="the rows database (never printed)")
    ap.add_argument("--measured-on", required=True, help="the 'measured_on' label of the list")
    ap.add_argument("--common", help="the extension checkout whose cut is measured")
    ap.add_argument("--out", required=True, type=Path, help="the list file to write")
    args = ap.parse_args(argv)
    if args.common:
        print("extensions:", load_common(args.common))
    if not stage_hooks.provides_adfree_cut_from_rows():
        print("no loaded extension provides adfree_cut_from_rows", file=sys.stderr)
        return 2
    conn = read_only_connection(args.database_url)
    doc, counts = build_list(conn, args.measured_on)
    conn.rollback()
    write_list(doc, args.out)
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
