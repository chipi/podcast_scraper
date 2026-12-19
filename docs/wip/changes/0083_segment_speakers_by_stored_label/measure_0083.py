"""0083's step 7 on c_m0083, a TEMPLATE copy of c_rc_walk (0055 to 0081 applied).

Usage: measure_0083.py DB_URL OUT_DIR. Prints counts and digests only, never transcript text.
Writes OUT_DIR/0083.gate.json and OUT_DIR/measure_0083.json. In order:

1. the before-state: per guarded table, an md5 over the eight items' rows and one over every other
   item's rows; §4's counts (pending segments under the listed labels, NULL-labelled segments);
2. the gate (``rows.gate_report``: the apply in a transaction rolled back); the state unchanged;
3. the apply: counts, receipts by table, verify; §4's after-counts;
4. a second apply refused;
5. the undo: the state equal to the before-state, the migration pending again;
6. the apply again: the after-state equal to the first apply's (item stamps aside).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from psycopg import sql
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

from podcast_scraper.upgrade import rows
from podcast_scraper.upgrade.migrations import m0083_segment_speakers_by_stored_label as m

URL, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
NATURALS = sorted(m.EXPECTED)
TABLES = ("segments", "search_chunks", "content_items", "evidence", "entities")
ORDER = {
    "segments": ("item_id", "document_id", "seq"),
    "search_chunks": ("chunk_id",),
    "content_items": ("item_id",),
    "evidence": ("evidence_id",),
    "entities": ("entity_id",),
}


def _items(conn: Connection) -> List[int]:
    return [
        int(r[0])
        for r in conn.execute(
            text("SELECT item_id FROM corpus.content_items WHERE natural_id = ANY(:n)"),
            {"n": NATURALS},
        ).all()
    ]


def _md5(conn: Connection, table: str, ids: List[int], inside: bool) -> str:
    if table == "entities" and not inside:
        return "-"
    where: sql.Composable = sql.SQL("true") if table == "entities" else sql.SQL("item_id = ANY(:i)")
    if not inside:
        where = sql.SQL("NOT ({})").format(where)
    statement = sql.SQL(
        "SELECT md5(coalesce(string_agg(md5(to_jsonb(t)::text), '' ORDER BY {}), ''))"
        " FROM {} t WHERE {}"
    ).format(
        sql.SQL(", ").join(map(sql.Identifier, ORDER[table])),
        sql.Identifier("corpus", table),
        where,
    )
    raw = conn.connection.driver_connection
    params = {} if table == "entities" else {"i": ids}
    return str(conn.execute(text(statement.as_string(raw)), params).scalar_one())


def state(engine: Engine) -> Dict[str, Any]:
    with engine.connect() as conn:
        ids = _items(conn)
        out: Dict[str, Any] = {"items": len(ids)}
        for t in TABLES:
            out[f"{t}_eight"] = _md5(conn, t, ids, True)
            out[f"{t}_other"] = _md5(conn, t, ids, False)
        out["status"] = conn.execute(
            text("SELECT status FROM corpus.corpus_migrations WHERE natural_id = :n"),
            {"n": m.MIGRATION_ID},
        ).scalar_one_or_none()
        return out


def counts(engine: Engine) -> Dict[str, Any]:
    """§4's integers: per entry the label's segments pending and named by the entity; the
    corpus's NULL-id labelled segments."""
    with engine.connect() as conn:
        per: Dict[str, Any] = {}
        for natural_id, entry in sorted(m.EXPECTED.items()):
            row = conn.execute(
                text(
                    "SELECT count(*) FILTER (WHERE s.speaker_id IS NULL),"
                    " count(*) FILTER (WHERE s.speaker_id = e.entity_id),"
                    " count(*) FILTER (WHERE s.speaker_id IS NOT NULL"
                    " AND s.speaker_id <> e.entity_id)"
                    " FROM corpus.segments s"
                    " JOIN corpus.content_items c ON c.item_id = s.item_id"
                    " JOIN corpus.entities e ON e.natural_id = :ent"
                    " WHERE c.natural_id = :item AND s.speaker_label = :label"
                ),
                {"item": natural_id, "label": entry.label, "ent": entry.entity},
            ).one()
            per[natural_id[:8]] = {"pending": row[0], "named": row[1], "other": row[2]}
        null_labelled = conn.execute(
            text(
                "SELECT count(*) FROM corpus.segments"
                " WHERE speaker_label IS NOT NULL AND speaker_id IS NULL"
            )
        ).scalar_one()
        return {
            "per_entry": per,
            "pending": sum(v["pending"] for v in per.values()),
            "named": sum(v["named"] for v in per.values()),
            "null_labelled_corpus": int(null_labelled),
        }


def stamp(label: str, t0: float) -> None:
    print(f"== {label} ({time.time() - t0:.0f} s)", flush=True)


migration = m.SegmentSpeakersByStoredLabelMigration
engine = create_engine(URL)
report: Dict[str, Any] = {}
t0 = time.time()

s0 = state(engine)
report["before"] = s0
report["counts_before"] = counts(engine)
stamp(
    "before " + json.dumps({k: v for k, v in report["counts_before"].items() if k != "per_entry"}),
    t0,
)

gate = rows.gate_report(
    engine,
    migration(),
    snapshot="c_rc_walk (rehearsal-final import plus rows migrations 0055 to 0081)",
    options={},
)
gate.pop("plan_inputs", None)
(OUT / "0083.gate.json").write_text(
    json.dumps(gate, indent=2, sort_keys=True, default=str, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
report["gate"] = {
    k: gate.get(k) for k in ("computed_class", "why", "rows_changed_by_table", "verify")
}
stamp("gate " + json.dumps(report["gate"], default=str), t0)
report["gate_left_state_unchanged"] = state(engine) == s0
print("gate left state unchanged:", report["gate_left_state_unchanged"], flush=True)

out = rows.run_migration(engine, migration(), options={})
res = out.result
report["apply"] = {
    k: res.get(k) for k in ("counts", "receipts_by_table", "receipts", "verify", "message")
}
stamp("apply " + json.dumps(report["apply"], default=str), t0)
s1 = state(engine)
report["after"] = s1
report["counts_after"] = counts(engine)
report["other_items_unchanged"] = {t: s1[f"{t}_other"] == s0[f"{t}_other"] for t in TABLES}
stamp(
    "after " + json.dumps({k: v for k, v in report["counts_after"].items() if k != "per_entry"}), t0
)
print("per entry after:", json.dumps(report["counts_after"]["per_entry"]), flush=True)
print("other items unchanged:", json.dumps(report["other_items_unchanged"]), flush=True)

try:
    rows.run_migration(engine, migration(), options={})
    report["second_apply"] = "APPLIED (unexpected)"
except rows.RowsRefused as exc:
    report["second_apply"] = f"refused: {exc}"
print("second apply:", report["second_apply"], flush=True)

undo = rows.undo_migration(engine, m.MIGRATION_ID)
report["undo"] = {k: undo.result.get(k) for k in ("receipts", "restored", "kept")}
s2 = state(engine)
report["undo_equals_before"] = {k: s2[k] == s0[k] for k in s0 if k != "status"}
report["status_after_undo"] = s2["status"]
stamp("undo " + json.dumps(report["undo"]), t0)
print(
    "undo equals before:",
    all(report["undo_equals_before"].values()),
    [k for k, v in report["undo_equals_before"].items() if not v],
    flush=True,
)

again = rows.run_migration(engine, migration(), options={})
s3 = state(engine)
report["reapply"] = {
    "receipts_by_table": again.result.get("receipts_by_table"),
    "verify": again.result.get("verify"),
}
report["reapply_equals_first"] = {
    k: s3[k] == s1[k] for k in s1 if k != "status" and not k.startswith("content_items")
}
stamp("reapply " + json.dumps(report["reapply"], default=str), t0)
print(
    "reapply equals first (content_items stamps aside):",
    all(report["reapply_equals_first"].values()),
    [k for k, v in report["reapply_equals_first"].items() if not v],
    flush=True,
)

(OUT / "measure_0083.json").write_text(
    json.dumps(report, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8"
)
print("MEASURE-0083: DONE", flush=True)
