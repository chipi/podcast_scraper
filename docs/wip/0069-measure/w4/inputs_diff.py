"""inputs_diff.py <url> [<url> ...]: what the rows identity build reads, digested, per database, in
one read-only REPEATABLE READ transaction each (the build's own _read_rows and _inputs_from_read),
plus table-level digests of its input tables. Same code for every database; writes nothing."""

import hashlib
import json
import sys
from pathlib import Path

from closelistening_common.identity import merge_rule as mr
from closelistening_common.identity.db import corpus_identity as ci
from sqlalchemy import create_engine, text

SPEC = Path(
    "/home/marko/.cache/claude-tmp/claude-1000/-work-closelistening-ingestion/"
    "c7059843-390b-47f6-9169-6a053b13ed9f/scratchpad/rehearsal/spec"
)
#: Each input table's row count and md5 over its rows' text, in text order.
TABLES = {
    "entities": (
        "select count(*), md5(coalesce(string_agg(t::text, '|' order by t::text), ''))"
        " from (select entity_id, natural_id, type, label, canonical_id from corpus.entities) t"
    ),
    "entity_identifiers": (
        "select count(*), md5(coalesce(string_agg(t::text, '|' order by t::text), ''))"
        " from corpus.entity_identifiers t"
    ),
    "item_entities": (
        "select count(*), md5(coalesce(string_agg(t::text, '|' order by t::text), ''))"
        " from corpus.item_entities t"
    ),
    "item_nodes": (
        "select count(*), md5(coalesce(string_agg(t::text, '|' order by t::text), ''))"
        " from corpus.item_nodes t"
    ),
    "bridge_sidecars": (
        "select count(*), md5(coalesce(string_agg(t::text, '|' order by t::text), ''))"
        " from (select item_id, kind, body from corpus.item_sidecars where kind = 'bridge') t"
    ),
}


def sha(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


for url in sys.argv[1:]:
    eng = create_engine(url)
    out: dict = {}
    with eng.connect() as conn:
        conn.execute(text("set transaction isolation level repeatable read read only"))
        read = ci._read_rows(conn, None)
        for name, q in TABLES.items():
            try:
                out[f"table:{name}"] = conn.execute(text(q)).one()
            except Exception as e:  # a table one dump lacks is a finding, not a crash
                conn.rollback()
                conn.execute(text("set transaction isolation level repeatable read read only"))
                out[f"table:{name}"] = f"error {type(e).__name__}"
        conn.rollback()
    items, served_canon, token = read.ledger
    out["read:ledger_items"] = (len(items), sha([repr(i) for i in items]))
    out["read:served_canonical_ids"] = (len(served_canon), sha(sorted(served_canon)))
    out["read:bridges"] = (len(read.bridges), sha([repr(b) for b in read.bridges]))
    out["read:published_build"] = read.published.build_id if read.published else None
    data, _same = ci._inputs_from_read(read, SPEC, mr.REVIEWED, mr.TOPIC_GROUPS)
    out["inputs"] = ci._decided(data.inputs)
    print("==", url.rsplit("/", 2)[-2:])
    for k, v in out.items():
        print(f"  {k}: {v}")
    eng.dispose()
