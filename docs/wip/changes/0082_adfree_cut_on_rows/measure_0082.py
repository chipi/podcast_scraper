"""0082's step 7 on c_m0082, a TEMPLATE copy of c_rc_walk (0078 to 0081 applied).

Usage: measure_0082.py DB_URL OUT_DIR COMMON_CHECKOUT. Common (the adfree_cut_from_rows owner) is
loaded through its entry-point shim, as 0081's measure loaded it. Prints counts and digests only,
never transcript text. Writes OUT_DIR/0082.gate.json and OUT_DIR/measure_0082.json. In order:

1. the before-state: per guarded table, an md5 over the 150 items' rows and one over every other
   item's rows; the receipts-free counts §4 predicts;
2. the gate (``rows.gate_report``: the apply in a transaction rolled back); the state unchanged;
3. the apply: counts, receipts by table, verify; the after-state checks of §4;
4. a second apply refused;
5. the undo: the state equal to the before-state, the migration pending again;
6. the apply again: the after-state equal to the first apply's.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# 0081 wrote the loader for Common's entry points; 0082 reuses it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "0081_bridge_ids_on_their_rows"))
import shim  # noqa: E402

print("extensions:", shim.load(sys.argv[3]), flush=True)

from psycopg import sql  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.engine import Connection, Engine  # noqa: E402

from podcast_scraper import stage_hooks  # noqa: E402
from podcast_scraper.upgrade import rows  # noqa: E402
from podcast_scraper.upgrade.migrations import m0082_adfree_cut_on_rows as m  # noqa: E402

URL, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
LISTED = json.loads(m.LIST_FILE.read_text(encoding="utf-8"))
NATURALS = sorted(r["item"] for r in LISTED["items"])
TABLES = (
    "segments",
    "documents",
    "evidence",
    "search_chunks",
    "podcast_ad_maps",
    "item_nodes",
    "item_entities",
    "item_sidecars",
    "content_items",
    "insights",
    "insight_support",
    "entities",
)
#: Per table, the ORDER BY that makes its md5 stable.
ORDER = {
    "segments": ("item_id", "document_id", "seq"),
    "documents": ("document_id",),
    "evidence": ("evidence_id",),
    "search_chunks": ("chunk_id",),
    "podcast_ad_maps": ("item_id", "document_id"),
    "item_nodes": ("item_id", "entity_id"),
    "item_entities": ("item_id", "entity_id", "role"),
    "item_sidecars": ("item_id", "kind"),
    "content_items": ("item_id",),
    "insights": ("insight_id",),
    "insight_support": ("insight_id", "evidence_id"),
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
    where: sql.Composable
    if table == "entities":
        where = sql.SQL("true")
    elif table == "insight_support":
        where = sql.SQL(
            "insight_id IN (SELECT insight_id FROM corpus.insights WHERE item_id = ANY(:i))"
        )
    else:
        where = sql.SQL("item_id = ANY(:i)")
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
            out[f"{t}_150"] = _md5(conn, t, ids, True)
            out[f"{t}_other"] = _md5(conn, t, ids, False)
        out["status"] = conn.execute(
            text("SELECT status FROM corpus.corpus_migrations WHERE natural_id = :n"),
            {"n": m.MIGRATION_ID},
        ).scalar_one_or_none()
        return out


def checks(engine: Engine) -> Dict[str, Any]:
    """§4's after-state on the 150: seqs 0..n-1, sha, slicing, ranges, counts."""
    with engine.connect() as conn:
        ids = _items(conn)
        docs = conn.execute(
            text(
                "SELECT d.document_id, d.body_sha256, d.version, d.change_kind"
                " FROM corpus.documents d"
                " WHERE d.item_id = ANY(:i) AND d.kind = 'transcript' AND d.variant = 'adfree'"
                " AND NOT EXISTS (SELECT 1 FROM corpus.documents s"
                " WHERE s.supersedes_id = d.document_id)"
            ),
            {"i": ids},
        ).all()
        c: Dict[str, int] = {
            "documents": len(docs),
            "seq_not_contiguous": 0,
            "sha_not_joined": 0,
            "corrected": 0,
            "evidence": 0,
            "evidence_not_slice": 0,
            "evidence_out_of_range": 0,
            "chunks": 0,
            "chunks_out_of_range": 0,
            "segments": 0,
        }
        for doc, sha, _version, kind in docs:
            segs = conn.execute(
                text("SELECT seq, text FROM corpus.segments WHERE document_id = :d ORDER BY seq"),
                {"d": doc},
            ).all()
            n = len(segs)
            c["segments"] += n
            c["seq_not_contiguous"] += [s[0] for s in segs] != list(range(n))
            joined = "".join(s[1] for s in segs)
            c["sha_not_joined"] += hashlib.sha256(joined.encode("utf-8")).hexdigest() != sha
            c["corrected"] += kind == "corrected"
            for cs, ce, txt, ss, es in conn.execute(
                text(
                    "SELECT char_start, char_end, text, start_seq, end_seq FROM corpus.evidence"
                    " WHERE document_id = :d"
                ),
                {"d": doc},
            ):
                c["evidence"] += 1
                c["evidence_not_slice"] += cs is None or joined[cs:ce] != txt
                c["evidence_out_of_range"] += not (0 <= ss <= es < n)
            for ss, es in conn.execute(
                text("SELECT start_seq, end_seq FROM corpus.search_chunks WHERE document_id = :d"),
                {"d": doc},
            ):
                c["chunks"] += 1
                c["chunks_out_of_range"] += not (0 <= ss <= es < n)
        c["admaps"] = int(
            conn.execute(
                text("SELECT count(*) FROM corpus.podcast_ad_maps WHERE item_id = ANY(:i)"),
                {"i": ids},
            ).scalar_one()
        )
        return c


def stamp(label: str, t0: float) -> None:
    print(f"== {label} ({time.time() - t0:.0f} s)", flush=True)


engine = create_engine(URL)
report: Dict[str, Any] = {"provides_hook": stage_hooks.provides_adfree_cut_from_rows()}
print("provides_hook:", report["provides_hook"], flush=True)
t0 = time.time()

s0 = state(engine)
report["before"] = s0
report["checks_before"] = checks(engine)
stamp("before " + json.dumps(report["checks_before"]), t0)

gate = rows.gate_report(
    engine,
    m.AdfreeCutOnRowsMigration(),
    snapshot="c_rc_walk (prod 2026-12-11 dump walked to rc; 0078-0081 applied)",
    options={},
)
gate.pop("plan_inputs", None)
(OUT / "0082.gate.json").write_text(
    json.dumps(gate, indent=2, sort_keys=True, default=str, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
report["gate"] = {
    k: gate.get(k) for k in ("computed_class", "why", "rows_changed_by_table", "verify")
}
stamp("gate " + json.dumps(report["gate"], default=str), t0)
report["gate_left_state_unchanged"] = state(engine) == s0
print("gate left state unchanged:", report["gate_left_state_unchanged"], flush=True)

out = rows.run_migration(engine, m.AdfreeCutOnRowsMigration(), options={})
res = out.result
report["apply"] = {
    k: res.get(k) for k in ("counts", "receipts_by_table", "receipts", "verify", "message")
}
stamp("apply " + json.dumps(report["apply"], default=str), t0)
s1 = state(engine)
report["after"] = s1
report["checks_after"] = checks(engine)
report["other_items_unchanged"] = {t: s1[f"{t}_other"] == s0[f"{t}_other"] for t in TABLES}
stamp("after " + json.dumps(report["checks_after"]), t0)
print("other items unchanged:", json.dumps(report["other_items_unchanged"]), flush=True)

try:
    rows.run_migration(engine, m.AdfreeCutOnRowsMigration(), options={})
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

again = rows.run_migration(engine, m.AdfreeCutOnRowsMigration(), options={})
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

(OUT / "measure_0082.json").write_text(
    json.dumps(report, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8"
)
print("MEASURE-0082: DONE", flush=True)
