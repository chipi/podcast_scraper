"""0068 step 4 numbers on m0068_snap: which items go in, which keys change, which search docs move.

In: the items whose row equals the old path's output on every key it holds (podcast: title,
bullets, short, text; news: summary), or, for news whose old parse failed, the old sanitiser's
output of the reply. Out: rows already equal to the new path, and rows equal to neither.
"""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

S = Path(sys.argv[1])
old = json.loads((S / "census_detail_old.json").read_text())
new = json.loads((S / "census_detail_new.json").read_text())
rows = json.loads((S / "snapshot_rows.json").read_text())
sanitized_raw = set(json.loads((S / "raw_rows_equal.json").read_text()))


def short(d):
    b = d["bullets"] or []
    return (b[0] if len(b) == 1 else " ".join(b[:2])) if b else (d["raw_text"] or "")


def podcast(d):
    s = short(d)
    return {
        "summary_title": d["title"],
        "summary_bullets": d["bullets"],
        "summary_short": s or None,
        "summary_text": (d["raw_text"] if d["status"] != "valid" and d["raw_text"] else s) or None,
    }


def news(d):
    b = [x for x in (d["bullets"] or []) if x.strip()]
    return {"summary": (" ".join(b[:2]) if b else (d["raw_text"] or "")).strip() or None}


inn, out = [], []
keys: Counter[Any] = Counter()
docs: Counter[Any] = Counter()
for ep in sorted(old):
    row = rows[ep]
    ta, ct = row["type_attrs"] or {}, row["content_type"]
    f = podcast if ct == "podcast_episode" else news
    fo, fn = f(old[ep]), f(new[ep])
    if fo == fn:
        out.append((ep, ct, "paths equal on what it stores"))
        continue
    held = {k: ta.get(k) for k in fo if k in ta}
    if all(held[k] == fn[k] for k in held):
        out.append((ep, ct, "already new"))
        continue
    if ep in sanitized_raw or all(held[k] == fo[k] for k in held):
        inn.append((ep, ct))
        for k in held:
            if held[k] != fn[k]:
                keys[(ct, k)] += 1
        if ct == "podcast_episode":
            ob, nb = old[ep]["bullets"], new[ep]["bullets"]
            docs["bullet docs changed"] += sum(1 for a, b in zip(ob, nb) if a != b)
            docs["summary_short docs changed"] += int(fo["summary_short"] != fn["summary_short"])
            docs["podcast items re-embedded"] += 1
        continue
    out.append((ep, ct, "row equals neither path"))

print(f"in: {len(inn)}  by type: {Counter(c for _, c in inn)}")
for k, v in sorted(keys.items()):
    print(f"  key changed {k}: {v}")
for k, v in docs.items():
    print(f"  {k}: {v}")
print(f"out: {len(out)}  {Counter(r for *_, r in out)}")
for ep, ct, r in out:
    if r != "paths equal on what it stores":
        print("  ", ep, ct, r)
(S / "predict_0068.json").write_text(json.dumps({"in": inn, "out": out}, indent=1))
