"""Read-only digests of every table 0082 touches, inside and outside the 263 listed items.

Usage (through ``rhxnoid_ro.py``, which passes the read-only URL as the second argument and keeps
it out of argv): ``rhxnoid_ro.py digests_0082.py OUT.json``. The per-table digest is
``measure_0082.py``'s: an md5 over each row's ``to_jsonb`` md5 in a fixed order. ``clusters`` and
``cluster_members`` have no ``item_id``: their "outside" is the rows that do not involve the
reviewed insights or the three lowered clusters. Prints and writes digests and counts only.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import create_engine, text

from podcast_scraper.upgrade.migrations import m0082_adfree_cut_on_rows as m

OUT, URL = Path(sys.argv[1]), sys.argv[2]
LISTED = json.loads(m.LIST_FILE.read_text(encoding="utf-8"))
NATURALS = sorted(r["item"] for r in LISTED["items"])
INSIGHTS = sorted(i["natural_id"] for i in LISTED["reviewed"]["insights"])
CLUSTERS = (22140, 26678, 4846)
#: Items per query: the read-only role has a statement timeout a whole-table digest would pass.
BATCH = 25

#: table -> (ORDER BY, kind): "item" has item_id, "support" goes through insights, "all" is whole.
TABLES: Dict[str, Any] = {
    "segments": ("item_id, document_id, seq", "item"),
    "documents": ("document_id", "item"),
    "evidence": ("evidence_id", "item"),
    "search_chunks": ("chunk_id", "item"),
    "podcast_ad_maps": ("item_id, document_id", "item"),
    "item_nodes": ("item_id, entity_id", "item"),
    "item_entities": ("item_id, entity_id, role", "item"),
    "item_sidecars": ("item_id, kind", "item"),
    "content_items": ("item_id", "item"),
    "insights": ("insight_id", "item"),
    "insight_attribution": ("insight_id, person_id", "item"),
    "insight_mentions": ("insight_id, kind, entity_id", "item"),
    "insight_support": ("insight_id, evidence_id", "support"),
    "cluster_members": ("member_id", "members"),
    "clusters": ("build_id, cluster_id", "clusters"),
    "entities": ("entity_id", "all"),
}


def digest(conn: Any, table: str, order: str, where: str, params: Dict[str, Any]) -> List[Any]:
    # table, order and where are this script's own literals; every value is a bound parameter
    sql = (
        "SELECT count(*), md5(coalesce(string_agg(md5(to_jsonb(t)::text), ''"  # nosec B608
        f" ORDER BY {order}), '')) FROM corpus.{table} t WHERE {where}"
    )
    n, h = conn.execute(text(sql), params).one()
    return [int(n), str(h)]


engine = create_engine(URL)
out: Dict[str, Any] = {}
with engine.connect() as conn:
    ids = [
        int(r[0])
        for r in conn.execute(
            text("SELECT item_id FROM corpus.content_items WHERE natural_id = ANY(:n)"),
            {"n": NATURALS},
        )
    ]
    out["items"] = len(ids)
    all_ids = [int(r[0]) for r in conn.execute(text("SELECT item_id FROM corpus.content_items"))]
    insight_ids = [
        int(r[0])
        for r in conn.execute(
            text("SELECT insight_id FROM corpus.insights WHERE natural_id = ANY(:n)"),
            {"n": INSIGHTS},
        )
    ]
    out["reviewed_insights_present"] = len(insight_ids)
    for table, (order, kind) in TABLES.items():
        if kind in ("item", "support"):
            where = (
                "item_id = ANY(:i)"
                if kind == "item"
                else "insight_id IN (SELECT insight_id FROM corpus.insights"
                " WHERE item_id = ANY(:i))"
            )
            for label, group in (("in", sorted(ids)), ("out", sorted(set(all_ids) - set(ids)))):
                n_rows, parts = 0, []
                for at in range(0, len(group), BATCH):
                    n, h = digest(conn, table, order, where, {"i": group[at : at + BATCH]})
                    n_rows += n
                    parts.append(h)
                out[f"{table}_{label}"] = [
                    n_rows,
                    hashlib.md5("".join(parts).encode("ascii")).hexdigest(),  # nosec B324
                ]
            print(table, out[f"{table}_in"][0], out[f"{table}_out"][0], flush=True)
            continue
        if kind == "members":
            ins = "coalesce(insight_id = ANY(:g), false)"
            outs = "NOT coalesce(insight_id = ANY(:g), false)"
            p: Dict[str, Any] = {"g": insight_ids}
        elif kind == "clusters":
            ins, outs = "cluster_id = ANY(:c)", "NOT (cluster_id = ANY(:c))"
            p = {"c": list(CLUSTERS)}
        else:
            ins, outs, p = "false", "true", {}
        out[f"{table}_in"] = digest(conn, table, order, ins, p)
        out[f"{table}_out"] = digest(conn, table, order, outs, p)
        print(table, out[f"{table}_in"][0], out[f"{table}_out"][0], flush=True)
    out["revision"] = int(
        conn.execute(text("SELECT revision FROM corpus.corpus_revision")).scalar_one()
    )
    out["status"] = conn.execute(
        text("SELECT status FROM corpus.corpus_migrations WHERE natural_id = :n"),
        {"n": m.MIGRATION_ID},
    ).scalar_one_or_none()
OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print("wrote", OUT.name, flush=True)
