"""Which top-level keys of two gate reports differ."""

import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
keys = sorted(set(a) | set(b))
diff = [k for k in keys if a.get(k) != b.get(k)]
print(f"{len(diff)} of {len(keys)} keys differ: {diff}")
for k in ("code", "code_digest", "measured_at", "plan_sha256", "rows_changed"):
    print(k, a.get(k), "->", b.get(k))
