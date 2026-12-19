"""0083's spot checks (a), (b), (c) and the entity controls of (g) on c_m0083 (applied).

Usage: measure3_0083.py DB_URL OUT_JSON. Counts, ids and digests only; segment text is hashed,
never printed. Ends with 0083 applied again, as it found it.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

from sqlalchemy import create_engine, text

from podcast_scraper.db import intents
from podcast_scraper.upgrade import rows
from podcast_scraper.upgrade.migrations import m0083_segment_speakers_by_stored_label as m

URL, OUT = sys.argv[1], Path(sys.argv[2])
engine = create_engine(URL)
report: Dict[str, Any] = {}
t0 = time.time()
MIG = m.SegmentSpeakersByStoredLabelMigration


def stamp(label: str) -> None:
    print(f"== {label} ({time.time() - t0:.0f} s)", flush=True)


def item_ids() -> Dict[str, int]:
    with engine.connect() as conn:
        return {
            str(n): int(i)
            for n, i in conn.execute(
                text(
                    "SELECT natural_id, item_id FROM corpus.content_items"
                    " WHERE natural_id = ANY(:n)"
                ),
                {"n": sorted(m.EXPECTED)},
            )
        }


def segment_reads() -> Dict[Tuple[str, int, int], Tuple[str, Any]]:
    """(a): ``item_segments`` of the eight items, raw and adfree: per (variant, item, seq), a hash
    of every column but ``speaker``, and ``speaker``."""
    out: Dict[Tuple[str, int, int], Tuple[str, Any]] = {}
    ids = sorted(item_ids().values())
    with engine.connect() as conn:
        for variant in ("raw", "adfree"):
            for row in intents.item_segments(conn, ids, variant):
                rest = {k: v for k, v in row.items() if k != "speaker"}
                h = hashlib.sha256(
                    json.dumps(rest, sort_keys=True, default=str).encode()
                ).hexdigest()
                out[(variant, int(row["item_id"]), int(row["seq"]))] = (h, row["speaker"])
    return out


def digest() -> Dict[str, Any]:
    with engine.connect() as conn:
        one = conn.execute(
            text(
                "SELECT"
                " (SELECT md5(string_agg(md5(to_jsonb(s)::text), '' ORDER BY s.document_id, s.seq))"
                "  FROM corpus.segments s WHERE s.item_id = ANY(:i)),"
                " (SELECT md5(string_agg(md5(to_jsonb(k)::text), '' ORDER BY k.chunk_id))"
                "  FROM corpus.search_chunks k WHERE k.item_id = ANY(:i)),"
                " (SELECT md5(string_agg(md5(to_jsonb(x)::text), '' ORDER BY x.entity_id))"
                "  FROM corpus.entities x),"
                " (SELECT count(*) FROM corpus.migration_receipts),"
                " (SELECT status FROM corpus.corpus_migrations WHERE natural_id = :m)"
            ),
            {"i": sorted(item_ids().values()), "m": m.MIGRATION_ID},
        ).one()
    return {
        "segments": one[0],
        "chunks": one[1],
        "entities": one[2],
        "receipts": one[3],
        "status": one[4],
    }


def refuse(name: str, migration: Any, do: str = "", undo: str = "", params: Any = None) -> None:
    """Break one thing, expect apply to refuse with nothing written, put it back."""
    before = digest()
    if do:
        with engine.begin() as conn:
            conn.execute(text(do), params or {})
    broken = digest()
    try:
        rows.run_migration(engine, migration, options={})
        result: Dict[str, Any] = {"refused": False}
    except rows.RowsRefused as exc:
        result = {"refused": True, "message": str(exc)[:500]}
    result["nothing_written"] = digest() == broken
    if not result["refused"]:
        rows.undo_migration(engine, m.MIGRATION_ID)
        result["undone_after_wrongly_applying"] = True
    if undo:
        with engine.begin() as conn:
            conn.execute(text(undo), params or {})
    result["restored"] = digest() == before
    report[f"control_{name}"] = result
    print(f"control {name}:", json.dumps(result), flush=True)


after = segment_reads()
stamp(f"segment reads after: {len(after)}")
undo = rows.undo_migration(engine, m.MIGRATION_ID)
stamp("undo " + json.dumps({k: undo.result.get(k) for k in ("receipts", "restored", "kept")}))
before = segment_reads()
keys_equal = set(before) == set(after)
speaker_only = [k for k in after if before[k][0] == after[k][0] and before[k][1] != after[k][1]]
other_diff = [k for k in after if before[k][0] != after[k][0]]
report["a"] = {
    "rows": len(after),
    "same_keys": keys_equal,
    "speaker_changed": len(speaker_only),
    "speaker_changed_by_variant": {
        v: sum(1 for k in speaker_only if k[0] == v) for v in ("raw", "adfree")
    },
    "speaker_was_null": sum(1 for k in speaker_only if before[k][1] is None),
    "other_columns_changed": len(other_diff),
    "speakers_after": sorted({str(after[k][1]) for k in speaker_only}),
}
print("(a):", json.dumps(report["a"]), flush=True)

# (b): another evidence speaker of 1019's item takes the listed label as its stored label.
first = next(k for k, v in sorted(m.EXPECTED.items()) if v.basis == m.STORED_LABEL)
with engine.connect() as conn:
    other = conn.execute(
        text(
            "SELECT p.entity_id, p.label FROM corpus.evidence ev"
            " JOIN corpus.content_items c ON c.item_id = ev.item_id"
            " JOIN corpus.entities p ON p.entity_id = ev.speaker_id"
            " JOIN corpus.entities want ON want.natural_id = :e"
            " WHERE c.natural_id = :i AND p.canonical_id <> want.entity_id"
            " ORDER BY p.entity_id LIMIT 1"
        ),
        {"i": first, "e": m.EXPECTED[first].entity},
    ).one_or_none()
if other is None:
    report["control_b"] = "no other evidence speaker in the item"
    print("control b: no other evidence speaker", flush=True)
else:
    refuse(
        "b_clash",
        MIG(),
        "UPDATE corpus.entities SET label = :l WHERE entity_id = :x",
        "UPDATE corpus.entities SET label = :old WHERE entity_id = :x",
        {"l": m.EXPECTED[first].label, "x": other[0], "old": other[1]},
    )

# (c): the list file with one entry removed, and with one entry added.
raw = json.loads(m.LIST_FILE.read_text(encoding="utf-8"))
tmp = Path(tempfile.mkdtemp(prefix="m0083c-", dir="/home/marko/.cache/ptg/t"))
for name, entries in (
    ("c_removed", raw["entries"][1:]),
    (
        "c_added",
        raw["entries"]
        + [
            {
                "item": "not-an-item",
                "label": "Nobody",
                "entity": "person:nobody",
                "basis": "stored_label",
            }
        ],
    ),
):
    path = tmp / f"{name}.json"
    path.write_text(json.dumps({**raw, "entries": entries}), encoding="utf-8")
    mig = MIG()
    mig.list_file = path
    refuse(name, mig)

# (g): entity-level controls.
twin = next(k for k, v in sorted(m.EXPECTED.items()) if v.basis == m.CANONICAL_TWIN)
with engine.connect() as conn:
    # A member of the twin's group that speaks in THIS item's evidence: an unrelated member of the
    # cluster (another episode's id) does not touch the entry, and the apply rightly goes ahead.
    w, a = conn.execute(
        text(
            "SELECT w.entity_id, min(a.entity_id) FROM corpus.entities w"
            " JOIN corpus.entities a ON a.canonical_id = w.entity_id AND a.entity_id <> w.entity_id"
            " JOIN corpus.evidence ev ON ev.speaker_id = a.entity_id"
            " JOIN corpus.content_items c ON c.item_id = ev.item_id AND c.natural_id = :i"
            " WHERE w.natural_id = :e GROUP BY w.entity_id"
        ),
        {"e": m.EXPECTED[twin].entity, "i": twin},
    ).one()
refuse(
    "g_twin_repointed",
    MIG(),
    "UPDATE corpus.entities SET canonical_id = entity_id WHERE entity_id = :a",
    "UPDATE corpus.entities SET canonical_id = :w WHERE entity_id = :a",
    {"a": a, "w": w},
)
refuse(
    "g_not_a_person",
    MIG(),
    "UPDATE corpus.entities SET type = 'org' WHERE natural_id = :e",
    "UPDATE corpus.entities SET type = 'person' WHERE natural_id = :e",
    {"e": m.EXPECTED[first].entity},
)
refuse(
    "g_not_its_own_canonical",
    MIG(),
    "UPDATE corpus.entities SET canonical_id = :w WHERE natural_id = :e",
    "UPDATE corpus.entities SET canonical_id = entity_id WHERE natural_id = :e",
    {"e": m.EXPECTED[first].entity, "w": w},
)

again = rows.run_migration(engine, MIG(), options={})
report["reapply"] = {
    "receipts_by_table": again.result.get("receipts_by_table"),
    "verify": again.result.get("verify"),
}
stamp("reapply " + json.dumps(report["reapply"], default=str))
report["a_after_reapply_equal"] = segment_reads() == after
print(
    "(a) reads after reapply equal the first apply's:", report["a_after_reapply_equal"], flush=True
)
OUT.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
print("MEASURE3-0083: DONE", flush=True)
