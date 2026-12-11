"""The reply snapshot's manifest against the prediction's 54 and its named exclusions."""

import json
import sys
from collections import Counter
from pathlib import Path

S, R = Path(sys.argv[1]), Path(sys.argv[2])
m = json.loads((R / "manifest.json").read_text())
pred = {ep for ep, _ in json.loads((S / "predict_0068.json").read_text())["in"]}
items = set(m["items"])
print("items:", len(items), "equal to the prediction's 54:", items == pred)
print("by type:", dict(Counter(v["content_type"] for v in m["items"].values())))
print("omitted:", dict(Counter(m["omitted"].values())))
for ep, why in sorted(m["omitted"].items()):
    if why not in ("paths equal", "no row"):
        print("  ", ep, why)
