"""dup_check.py <db> <list.json>: check new names over episodes.

Apply list's new names over listed episodes' CURRENT voice names (label most
raw segments carry, read-only). Report any episode where one name ends on two
voices, and each half-applied swap (listed voice takes name another keeps)."""

import json
import sys
from collections import Counter, defaultdict

from sqlalchemy import create_engine, text

db, path = sys.argv[1], sys.argv[2]
entries = json.load(open(path, encoding="utf-8"))
by_item: defaultdict = defaultdict(dict)
for e in entries:
    by_item[e["item_id"]][e["voice"]] = e["new"]
eng = create_engine(f"postgresql://podcast:podcast@127.0.0.1:32784/{db}")
problems = 0
with eng.connect() as c:
    c.execute(text("set transaction read only"))
    for item, changes in sorted(by_item.items()):
        rows = c.execute(
            text(
                "select s.voice_id, s.speaker_label, count(*) from "
                "corpus.segments s join corpus.documents d using "
                "(item_id, document_id) where s.item_id=:i and "
                "d.variant='raw' and d.kind='transcript' and "
                "d.supersedes_id is null and s.voice_id is not null "
                "group by 1, 2"
            ),
            {"i": item},
        ).all()
        cur: dict = {}
        for v, label, n in sorted(rows, key=lambda r: -r[2]):
            cur.setdefault(v, label if label and label != v else None)
        after = {v: changes.get(v, name) if v in changes else name for v, name in cur.items()}
        dup = [n for n, k in Counter(x for x in after.values() if x).items() if k > 1]
        if dup:
            problems += 1
            print(f"DUPLICATE item {item}: {dup} | after {after}")
print("episodes checked:", len(by_item), "| with a duplicate name after:", problems)
