"""Item 28, the exact pass over the screen (eval's condition): each screened item's served bodies
rebuilt with Public's own joined_body, tokens at the measured 3.48 chars per token.

Read-only on rhx_clone_rebuild4; the URL is never printed. Prints counts and item ids only.
"""

import json
import re
import sys

import sqlalchemy as sa

from podcast_scraper.db.importers.corpus_documents import joined_body, served_document

W1, W2, RESERVE, INSTRUCTIONS = 65_536, 131_072, 16_384, 2_048
LO, HI = W1 - RESERVE - INSTRUCTIONS, W2 - RESERVE - INSTRUCTIONS
RATE = 3.48
OUT = sys.argv[2]

raw = open(sys.argv[1]).read().strip()
engine = sa.create_engine(re.sub(r"@[^/]+/", "@127.0.0.1:33400/", raw))
CURRENT = """
select d.document_id from corpus.documents d
where not exists (select 1 from corpus.documents n where n.supersedes_id = d.document_id)
"""
PART = """
select item_id, document_id, sum(length(text)) + count(*) * 25
from corpus.segments_p{n:02d} group by item_id, document_id
"""
results = []
with engine.connect() as conn:
    conn.execute(sa.text("set transaction read only"))
    current = {r[0] for r in conn.execute(sa.text(CURRENT))}
    longest: dict = {}
    for n in range(16):
        for item, doc, chars in conn.execute(sa.text(PART.format(n=n))):
            if doc in current and chars > longest.get(item, 0):
                longest[item] = chars
    screen = sorted(i for i, c in longest.items() if c / 3.15 > LO)
    for item in screen:
        for kind in ("transcript", "article"):
            for variant in ("adfree", "raw", "cleaned"):
                served = served_document(conn, item, kind, variant)
                if served is None:
                    continue
                body = joined_body(conn, item, served[0])
                tokens = int(len(body) / RATE)
                results.append(
                    {
                        "item": item,
                        "kind": kind,
                        "variant": variant,
                        "chars": len(body),
                        "tokens": tokens,
                        "band": (
                            "affected"
                            if LO < tokens <= HI
                            else ("both" if tokens > HI else "neither")
                        ),
                    }
                )
json.dump({"screen": screen, "rows": results}, open(OUT, "w"))
print(f"screened items (3.15, +25/segment): {len(screen)}")
for kind, variant in (
    ("transcript", "adfree"),
    ("transcript", "raw"),
    ("transcript", "cleaned"),
    ("article", "raw"),
    ("article", "cleaned"),
):
    rows = [r for r in results if r["kind"] == kind and r["variant"] == variant]
    hit = [r for r in rows if r["band"] == "affected"]
    both = [r for r in rows if r["band"] == "both"]
    print(
        f"{kind}/{variant}: served {len(rows)}; affected {len(hit)}; over both {len(both)}; "
        f"max overflow {max((r['tokens'] - LO for r in hit), default=0)}; "
        f"items {[r['item'] for r in hit][:40]}{' ...' if len(hit) > 40 else ''}"
    )
