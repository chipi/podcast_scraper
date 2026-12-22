"""Item 28 measure (registered with eval before this read): items whose longest current body would
be clipped under the declared 65536 window but not under an assumed advertised 131072.

Read-only on rhx_clone_rebuild4; the URL is never printed. Prints counts and item ids only.
"""

import re
import sys

import sqlalchemy as sa

W1, W2, RESERVE, INSTRUCTIONS = 65_536, 131_072, 16_384, 2_048
LABEL_CHARS = 25
LO, HI = W1 - RESERVE - INSTRUCTIONS, W2 - RESERVE - INSTRUCTIONS

raw = open(sys.argv[1]).read().strip()
engine = sa.create_engine(re.sub(r"@[^/]+/", "@127.0.0.1:33400/", raw))
CURRENT = """
select d.document_id from corpus.documents d
where not exists (select 1 from corpus.documents n where n.supersedes_id = d.document_id)
"""
PART = """
select item_id, document_id, sum(length(text)) + count(*) * :label
from corpus.segments_p{n:02d} group by item_id, document_id
"""
with engine.connect() as conn:
    conn.execute(sa.text("set transaction read only"))
    kinds = conn.execute(
        sa.text(
            "select kind, variant, count(*) from corpus.documents group by 1, 2 order by 3 desc"
        )
    ).fetchall()
    current = {r[0] for r in conn.execute(sa.text(CURRENT))}
    longest: dict = {}
    for n in range(16):
        for item, doc, chars in conn.execute(sa.text(PART.format(n=n)), {"label": LABEL_CHARS}):
            if doc in current and chars > longest.get(item, 0):
                longest[item] = chars
rows = list(longest.items())
print("document kinds/variants:", kinds)
print(f"items with segment bodies: {len(rows)}")
for rate in (3.15, 3.48):
    est = sorted(((int(chars / rate), item) for item, chars in rows), reverse=True)
    hit = [(t, i) for t, i in est if LO < t <= HI]
    over = [(t, i) for t, i in est if t > HI]
    print(
        f"rate {rate}: affected {len(hit)} (tokens > {LO} and <= {HI}); above both {len(over)}; "
        f"max overflow over {LO}: {max((t - LO for t, _ in hit), default=0)}"
    )
    print(f"  affected items: {[i for _, i in hit]}")
    print(f"  5 longest (est tokens, item): {est[:5]}")
