"""0083's step-7 remainder on c_m0083 (applied): check-corpus after and before, a negative control,
per-voice excerpts. Outside the repo: it loads Common through 0081's shim.

Usage: measure2_0083.py DB_URL COMMON_CHECKOUT PUBLIC_WORKTREE OUT_JSON. Prints counts, ids,
labels and digests only, never segment text. Ends with 0083 applied again, as it found it.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(sys.argv[3]) / "docs/wip/changes/0081_bridge_ids_on_their_rows"))
import shim  # noqa: E402

print("extensions:", shim.load(sys.argv[2]), flush=True)

from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.engine import Engine  # noqa: E402

from podcast_scraper.db import corpus_checks, intents  # noqa: E402
from podcast_scraper.upgrade import rows  # noqa: E402
from podcast_scraper.upgrade.migrations import (  # noqa: E402
    m0083_segment_speakers_by_stored_label as m,
)

URL, OUT = sys.argv[1], Path(sys.argv[4])
engine = create_engine(URL)
report: Dict[str, Any] = {}
t0 = time.time()


def stamp(label: str) -> None:
    print(f"== {label} ({time.time() - t0:.0f} s)", flush=True)


def checks() -> Dict[str, int]:
    with engine.connect() as conn:
        res = corpus_checks.run_checks(conn, corpus_checks.select_checks(None))
    return {r.name: r.count for r in res}


def digest(e: Engine) -> Dict[str, Any]:
    """md5 over the eight items' segments and chunks, the eight entities, and 0083's status."""
    with e.connect() as conn:
        one = conn.execute(
            text(
                "SELECT"
                " (SELECT md5(string_agg(md5(to_jsonb(s)::text), '' ORDER BY s.document_id, s.seq))"
                "  FROM corpus.segments s JOIN corpus.content_items c USING (item_id)"
                "  WHERE c.natural_id = ANY(:n)),"
                " (SELECT md5(string_agg(md5(to_jsonb(k)::text), '' ORDER BY k.chunk_id))"
                "  FROM corpus.search_chunks k JOIN corpus.content_items c USING (item_id)"
                "  WHERE c.natural_id = ANY(:n)),"
                " (SELECT md5(string_agg(md5(to_jsonb(x)::text), '' ORDER BY x.entity_id))"
                "  FROM corpus.entities x WHERE x.natural_id = ANY(:e)),"
                " (SELECT status FROM corpus.corpus_migrations WHERE natural_id = :m)"
            ),
            {
                "n": sorted(m.EXPECTED),
                "e": sorted({v.entity for v in m.EXPECTED.values()}),
                "m": m.MIGRATION_ID,
            },
        ).one()
    return {"segments": one[0], "chunks": one[1], "entities": one[2], "status": one[3]}


def excerpts() -> List[Dict[str, Any]]:
    """Per entry, the first three listed segments of its adfree document: seq, label, the
    speaker's canonical id and shown label (display name else label), voice_type. No text."""
    out = []
    with engine.connect() as conn:
        for natural_id, entry in sorted(m.EXPECTED.items()):
            for r in conn.execute(
                text(
                    "SELECT d.variant, s.seq, s.speaker_label, k.natural_id,"
                    " k.entity_id, s.voice_type"
                    " FROM corpus.segments s"
                    " JOIN corpus.content_items c ON c.item_id = s.item_id"
                    " JOIN corpus.documents d ON d.document_id = s.document_id"
                    " LEFT JOIN corpus.entities p ON p.entity_id = s.speaker_id"
                    " LEFT JOIN corpus.entities k ON k.entity_id = p.canonical_id"
                    " WHERE c.natural_id = :i AND s.speaker_label = :l AND d.variant = 'adfree'"
                    " ORDER BY s.seq LIMIT 3"
                ),
                {"i": natural_id, "l": entry.label},
            ):
                out.append(
                    {
                        "item": natural_id[:8],
                        "variant": r[0],
                        "seq": r[1],
                        "label": r[2],
                        "speaker": r[3],
                        "shown": intents.shown_label(conn, [r[4]]).get(r[4]) if r[4] else None,
                        "voice_type": r[5],
                    }
                )
    return out


def control(name: str, do: str, undo: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Break one rule in the rows, expect apply to refuse with nothing written, put it back."""
    before = digest(engine)
    with engine.begin() as conn:
        conn.execute(text(do), params)
    broken = digest(engine)
    try:
        rows.run_migration(engine, m.SegmentSpeakersByStoredLabelMigration(), options={})
        result: Dict[str, Any] = {"refused": False}
    except rows.RowsRefused as exc:
        result = {"refused": True, "message": str(exc)[:600]}
    result["nothing_written"] = digest(engine) == broken
    with engine.begin() as conn:
        conn.execute(text(undo), params)
    result["restored"] = digest(engine) == before
    print(f"control {name}:", json.dumps(result), flush=True)
    return result


report["checks_after"] = checks()
stamp("checks after: " + json.dumps({k: v for k, v in report["checks_after"].items() if v}))
report["excerpts_after"] = excerpts()

undo = rows.undo_migration(engine, m.MIGRATION_ID)
report["undo"] = {k: undo.result.get(k) for k in ("receipts", "restored", "kept")}
stamp("undo " + json.dumps(report["undo"]))
report["checks_before"] = checks()
stamp("checks before: " + json.dumps({k: v for k, v in report["checks_before"].items() if v}))
report["excerpts_before"] = excerpts()

first = sorted(m.EXPECTED)[0]
report["control_voice_type"] = control(
    "voice_type",
    "UPDATE corpus.segments SET voice_type = 'cameo' WHERE (document_id, seq) = ("
    " SELECT s.document_id, s.seq FROM corpus.segments s"
    " JOIN corpus.content_items c USING (item_id)"
    " WHERE c.natural_id = :i AND s.speaker_label = :l ORDER BY s.document_id, s.seq LIMIT 1)",
    "UPDATE corpus.segments SET voice_type = NULL WHERE (document_id, seq) = ("
    " SELECT s.document_id, s.seq FROM corpus.segments s"
    " JOIN corpus.content_items c USING (item_id)"
    " WHERE c.natural_id = :i AND s.speaker_label = :l ORDER BY s.document_id, s.seq LIMIT 1)",
    {"i": first, "l": m.EXPECTED[first].label},
)
stored = next(k for k, v in sorted(m.EXPECTED.items()) if v.basis == m.STORED_LABEL)
report["control_label"] = control(
    "label",
    "UPDATE corpus.entities SET label = label || ' (control)' WHERE natural_id = :e",
    "UPDATE corpus.entities SET label = left(label, length(label) - length(' (control)'))"
    " WHERE natural_id = :e",
    {"e": m.EXPECTED[stored].entity},
)

again = rows.run_migration(engine, m.SegmentSpeakersByStoredLabelMigration(), options={})
report["reapply"] = {
    "receipts_by_table": again.result.get("receipts_by_table"),
    "verify": again.result.get("verify"),
}
stamp("reapply " + json.dumps(report["reapply"], default=str))
report["checks_after_again"] = checks()
report["checks_after_again_equal"] = report["checks_after_again"] == report["checks_after"]
report["checks_changed"] = {
    k: (report["checks_before"][k], report["checks_after"][k])
    for k in report["checks_after"]
    if report["checks_before"].get(k) != report["checks_after"][k]
}
print("checks changed:", json.dumps(report["checks_changed"]), flush=True)
print("checks after reapply equal:", report["checks_after_again_equal"], flush=True)
OUT.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
print("MEASURE2-0083: DONE", flush=True)
