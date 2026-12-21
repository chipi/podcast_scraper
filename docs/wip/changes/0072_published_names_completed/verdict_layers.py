"""Verdicts against 0049's list: kinds, the m0035 apply rule, and swap pairs (a voice's old name is
another voice's new name in the same episode; an approximation of Common m0037 swap_groups).
Written by the step-6 advisor; read only."""

import collections
import json
from collections import Counter
from typing import Any

d = "/work/closelistening/wt-b3walk/docs/wip/changes/0072_published_names_completed"
voices = json.load(open(f"{d}/0049_list.json"))["voices"]
print("entries", len(voices))
ek: dict[tuple[Any, Any], tuple[Any, Any]] = {(e[0], e[1]): (e[2], e[4]) for e in voices}
rows = [line for line in open(f"{d}/0049_verdicts.tsv") if not line.startswith("#")]
hdr = rows[0].rstrip("\n").split("\t")
vs = [dict(zip(hdr, r.rstrip("\n").split("\t"))) for r in rows[1:] if r.strip()]
print("verdict rows", len(vs))
c: Counter[tuple[Any, ...]] = collections.Counter()
for v in vs:
    e = ek.get((v["episode_id"], v["voice"]))
    kind = None if e is None else ("unnaming" if not e[1] else ("naming" if not e[0] else "rename"))
    c[(kind, v["verdict"], v["basis"])] += 1
for k in sorted(c, key=str):
    print(k, c[k])
# not applied under m0035 rule
na = []
for v in vs:
    e = ek.get((v["episode_id"], v["voice"]))
    if e is None:
        continue
    ok = (e[1] and v["verdict"] in ("CORRECT", "CORRECT_MISSPELLED")) or (
        not e[1] and v["verdict"] == "WRONG_PERSON"
    )
    if not ok:
        na.append((v["episode_id"][:8], v["voice"], e, v["verdict"], v["basis"]))
print("not applied by m0035 rule:", len(na))
for x in na:
    print("  ", x)
# swap groups
by_ep: collections.defaultdict[Any, list[tuple[tuple[Any, Any], Any, Any]]] = (
    collections.defaultdict(list)
)
for k, (old, new) in ek.items():
    by_ep[k[0]].append((k, old, new))
pairs = []
for ep, ks in by_ep.items():
    for a in ks:
        for b in ks:
            # Both directions, as m0037's swap_groups: a's old name is b's new one (a != b).
            if a[0] != b[0] and a[1] and b[2] and str(a[1]).lower() == str(b[2]).lower():
                pairs.append((ep[:8], a[0][1], b[0][1], a[1]))
print("swap pairs", len(pairs))
for p in pairs:
    print("  ", p)
missing = [k for k in ek if k not in {(v["episode_id"], v["voice"]) for v in vs}]
print("listed without verdict", len(missing))
