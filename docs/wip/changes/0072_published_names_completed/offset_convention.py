"""Which convention do evidence start_offset/end_offset follow? Tries the two readings on 2,000
stored quotes and counts how many slice to their text. Read only. Usage: offset_convention.py DB_URL
"""

import sys
from collections import Counter

from sqlalchemy import create_engine, text

C: Counter[str] = Counter()
with create_engine(sys.argv[1]).connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    rows = conn.execute(
        text(
            "select e.item_id, e.document_id, e.start_seq, e.start_offset,"
            " e.end_seq, e.end_offset, e.text from corpus.evidence e order by"
            " e.evidence_id limit 2000"
        )
    ).all()
    for r in rows:
        segs = conn.execute(
            text(
                "select seq, text from corpus.segments where item_id=:i and document_id=:d"
                " and seq between :a and :b order by seq"
            ),
            {"i": r.item_id, "d": r.document_id, "a": r.start_seq, "b": r.end_seq},
        ).all()
        joined = "".join(s.text for s in segs)
        last_start = len(joined) - len(segs[-1].text) if segs else 0
        a = joined[r.start_offset : last_start + r.end_offset]
        C["end_offset is exclusive, within the end segment: slices"] += a == r.text
        b = joined[r.start_offset : last_start + r.end_offset + 1]
        C["end_offset is inclusive: slices"] += b == r.text
        C["quotes"] += 1
    conn.rollback()
for k, n in sorted(C.items()):
    print(f"{n:>6}  {k}")
