"""why.py <url> <feeds_spec_root> <out.json> <id>...: the new ledger's clusters holding each id,
with each member's candidate (scopes, items, kinds), read-only."""

import json
import sys
from pathlib import Path

from closelistening_common.identity.db import ledger_inputs as LI
from closelistening_common.stages.identity import ledger as L
from sqlalchemy import create_engine, text

url, spec_root, out_path, ids = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
engine = create_engine(url)
with engine.connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    read = L.ledger_rows(conn)
    conn.rollback()
led = L.ledger_from_rows_read(read, spec_root)
cands = LI.candidates(read[0])
out: dict = {}
for want in ids:
    for cl in led["clusters_payload"].get("clusters", []):
        members = [m["id"] if isinstance(m, dict) else m for m in cl.get("members", [])]
        if want in members:
            out[want] = {
                "canonical": cl["canonical_id"],
                "cluster": {k: v for k, v in cl.items() if k != "members"},
                "members": {
                    m: {
                        "name": getattr(cands.get(m), "name", None),
                        "items": len(getattr(cands.get(m), "episodes", ()) or ()),
                        "scopes": sorted(getattr(cands.get(m), "scopes", ()) or ())[:6],
                    }
                    for m in members
                },
            }
            break
    else:
        out[want] = None
print(json.dumps(out, indent=1, default=str)[:12000])
out_path.write_text(json.dumps(out, indent=1, default=str))
