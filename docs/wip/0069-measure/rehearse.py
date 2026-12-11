"""rehearse.py <url> <feeds_spec_root> <out.json>: 0069's rehearsal, nothing kept.

The nightly's identity build (corpus_identity.build_identity_on) with the code on PYTHONPATH, in
one transaction that is rolled back. Reads the person and org member -> canonical map before and
after the build inside it, and reports what the build changes: members whose canonical moves,
served canonicals no longer canonical, new entities, and the build's own report."""

import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from closelistening_common.identity.db import corpus_identity as ci
from sqlalchemy import create_engine, text

url, spec_root, out_path = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
MAP = text(
    "SELECT e.natural_id, c.natural_id FROM corpus.entities e"
    " JOIN corpus.entities c ON c.entity_id = e.canonical_id"
    " WHERE e.type IN ('person', 'org')"
)
engine = create_engine(url)
with engine.connect() as conn:
    tx = conn.begin()
    before: dict = dict(conn.execute(MAP).all())
    t0 = time.perf_counter()
    report = ci.build_identity_on(conn, spec_root, now=datetime.now(timezone.utc))
    seconds = round(time.perf_counter() - t0, 1)
    after: dict = dict(conn.execute(MAP).all())
    tx.rollback()

moved = {k: [before[k], v] for k, v in after.items() if k in before and before[k] != v}
canon_before = set(before.values())
canon_after = set(after.values())
lost = sorted(canon_before - canon_after)
summary = {
    "seconds": seconds,
    "unchanged": report.unchanged,
    "members": {"before": len(before), "after": len(after), "new": len(set(after) - set(before))},
    "canonicals": {"before": len(canon_before), "after": len(canon_after)},
    "moved": len(moved),
    "moved_by_kind": dict(Counter(k.split(":", 1)[0] for k in moved)),
    "canonicals_no_longer_canonical": len(lost),
    "report": {
        "clusters": report.clusters,
        "merged": report.merged,
        "members": report.members,
        "canonical_moved": report.canonical_moved,
        "decisions": report.decisions,
        "refusals": {k: len(v) for k, v in report.refusals.items()},
    },
}
print(json.dumps(summary, indent=1))
out_path.write_text(
    json.dumps({**summary, "moved_ids": dict(sorted(moved.items())), "lost": lost}, indent=1)
)
