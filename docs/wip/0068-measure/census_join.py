"""Join the old and new summary paths: the episodes whose stored summary the fix changes."""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

S = Path(sys.argv[1])
old = json.loads((S / "census_old.json").read_text())
new = json.loads((S / "census_new.json").read_text())
kinds: Counter[Any] = Counter()
changed = []
for ep in sorted(old):
    o, n = old[ep], new[ep]
    if o["bullets"] == n["bullets"] and o["ok"] == n["ok"]:
        continue
    if not o["ok"] and n["ok"]:
        kind = "old failed, new parses"
    elif o["ok"] and not n["ok"]:
        kind = "old parsed, new fails"
    elif len(o["bullets"]) != len(n["bullets"]):
        kind = "bullet count differs"
    else:
        kind = "same count, words restored"
    kinds[kind] += 1
    changed.append(
        {
            "episode": ep,
            "trace_id": o["trace_id"],
            "start": o["start"],
            "kind": kind,
            "old_lens": ",".join(str(len(b)) for b in (o["bullets"] or [])),
            "new_lens": ",".join(str(len(b)) for b in (n["bullets"] or [])),
        }
    )
(S / "census_changed.json").write_text(json.dumps(changed, ensure_ascii=False, indent=1))
print(f"episodes: {len(old)}; the fix changes {len(changed)}")
for k, v in kinds.most_common():
    print(f"  {k}: {v}")
