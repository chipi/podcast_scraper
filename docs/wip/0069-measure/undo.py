"""undo.py <url> <spec_root> <phase> <out.json>: the undo proof on a throwaway copy.

phase "baseline": read the person/org member -> canonical map (and served canonical set).
phase "build": run the nightly's build with the code on PYTHONPATH and COMMIT it, then read the
map. Run "build" with 0069's code, then with the previous release's, and compare each map to
the baseline's."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from closelistening_common.identity.db import corpus_identity as ci
from sqlalchemy import create_engine, text

url, spec, phase, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
MAP = text(
    "SELECT e.natural_id, c.natural_id FROM corpus.entities e"
    " JOIN corpus.entities c ON c.entity_id = e.canonical_id"
    " WHERE e.type IN ('person', 'org')"
)
engine = create_engine(url)
report = None
if phase == "build":
    with engine.begin() as conn:
        r = ci.build_identity_on(conn, spec, now=datetime.now(timezone.utc))
        report = {"build_id": r.build_id, "unchanged": r.unchanged, "moved": r.canonical_moved}
with engine.connect() as conn:
    m: dict = dict(conn.execute(MAP).all())
out.write_text(json.dumps({"report": report, "map": m}, indent=0), encoding="utf-8")
print(phase, report, "members", len(m), "canonicals", len(set(m.values())))
