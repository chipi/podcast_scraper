"""served_check.py <baseline.json> <out.json>: run under the code on PYTHONPATH with
PODCAST_CORPUS_SERVED_FROM_ROWS=1 and the database env set. A temp root holds an
identity_ledger.json stamped with W4's rule version (/2): the file the old code would refuse. Then:
- read_ledger(root): the file's state for this code (version_mismatch expected under the previous
  release);
- served_id_map(root): the joins this code serves, compared member by member with the baseline map
  (a member absent from the served map serves as itself)."""

import json
import sys
import tempfile
from pathlib import Path

from closelistening_common.stages.identity import ledger as L

baseline = json.load(open(sys.argv[1], encoding="utf-8"))["map"]
root = Path(tempfile.mkdtemp(prefix="w4-undo-root-"))
(root / L.LEDGER_NAME).write_text(
    json.dumps(
        {
            "schema_version": L.LEDGER_SCHEMA_VERSION,
            "rule_version": "cluster-person-no-bridge-guarded-publisher-verified/2",
            "built_at": "2026-12-13T00:00:00Z",
            "blocked_joins": [],
            "clusters_payload": {"clusters": []},
        }
    ),
    encoding="utf-8",
)
_doc, state = L.read_ledger(root)
served = L.served_id_map(root)
diff = {m: (c, served.get(m, m)) for m, c in baseline.items() if served.get(m, m) != c}
joined = sum(1 for m, c in baseline.items() if m != c)
out = {
    "code_rule_version": L.RULE_VERSION,
    "file_state": state,
    "served_entries": len(served),
    "baseline_members": len(baseline),
    "baseline_joined_members": joined,
    "differ": len(diff),
    "sample": dict(sorted(diff.items())[:20]),
}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf-8")
print({k: v for k, v in out.items() if k != "sample"})
