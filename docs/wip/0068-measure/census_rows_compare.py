"""Compare the snapshot's rows with each path's derived fields, field by field.

Rows: snapshot_rows.json (natural_id -> {content_type, type_attrs}), exported by psql.
Podcast fields: summary_title, summary_bullets, summary_short (bullet 0 + " " + bullet 1),
summary_text (raw_text when the schema is not valid, else the short). News: summary (bullet 0 +
" " + bullet 1, else raw_text). Prints, per field, how many rows equal the old path, the new path,
or neither, and lists each item that equals neither on any field it holds.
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


def short(d):
    b = d["bullets"] or []
    return (b[0] if len(b) == 1 else " ".join(b[:2])) if b else (d["raw_text"] or "")


def podcast_fields(d):
    s = short(d)
    return {
        "summary_title": d["title"],
        "summary_bullets": d["bullets"],
        "summary_short": s or None,
        "summary_text": (d["raw_text"] if d["status"] != "valid" and d["raw_text"] else s) or None,
    }


def news_fields(d):
    b = [x for x in (d["bullets"] or []) if x.strip()]
    text = " ".join(b[:2]) if b else (d["raw_text"] or "")
    return {"summary": text.strip() or None}


tally: Counter[Any] = Counter()
odd = []
for ep in sorted(old):
    row = rows.get(ep)
    if row is None:
        tally["no row"] += 1
        continue
    ta = row["type_attrs"] or {}
    fields = podcast_fields if row["content_type"] == "podcast_episode" else news_fields
    fo, fn = fields(old[ep]), fields(new[ep])
    for key in fo:
        have = ta.get(key)
        state = "old" if have == fo[key] else "new" if have == fn[key] else "neither"
        if fo[key] == fn[key]:
            state += " (paths equal)"
        tally[(row["content_type"], key, state)] += 1
        if state == "neither":
            odd.append((ep, key, (str(have)[:60] if have is not None else None)))
for k, v in sorted(tally.items(), key=str):
    print(v, k)
print(f"neither: {len(odd)}")
for o in odd[:40]:
    print("  ", o)
