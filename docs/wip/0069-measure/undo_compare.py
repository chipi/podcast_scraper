"""undo_compare.py <baseline.json> <other.json>: members whose canonical differs."""

import json
import sys

a = json.load(open(sys.argv[1], encoding="utf-8"))["map"]
b = json.load(open(sys.argv[2], encoding="utf-8"))["map"]
diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
print("differ:", len(diff))
for k, v in sorted(diff.items())[:30]:
    print(k, v)
