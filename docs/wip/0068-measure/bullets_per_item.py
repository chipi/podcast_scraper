"""How many changing bullet docs each of the 26 podcast items has."""

import json
import sys
from collections import Counter
from pathlib import Path

S = Path(sys.argv[1])
docs = json.loads((S / "search_docs.json").read_text())
per = Counter(d["item"] for d in docs if d["kind"] == "summary" and d["changes"])
print("items:", len(per), "distribution (changed bullets -> items):", dict(Counter(per.values())))
shorts = {d["item"] for d in docs if d["kind"] == "summary_short" and d["changes"]}
low = {
    d["item"]
    for d in docs
    if d["kind"] == "summary" and d["changes"] and int(d["object_id"].rsplit("#b", 1)[1]) < 2
}
print(
    "short changes:",
    len(shorts),
    "items with a changed bullet 0 or 1:",
    len(low),
    "same set:",
    shorts == low,
)
