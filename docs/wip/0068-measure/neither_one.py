"""For items the snapshot maker called 'row equals neither path': row vs old vs new, key by key.

Prints lengths and the first differing position only (no summary text), so the cause can be named.
"""

import json
import sys
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine

from podcast_scraper.upgrade.migrations import m0068_summaries_from_stored_replies as m

S, url = Path(sys.argv[1]), sys.argv[2]
ids = sys.argv[3:]
latest: dict[str, dict[str, Any]] = {}
for line in (S / "lf_summaries_all.jsonl").read_text(encoding="utf-8").splitlines():
    g = json.loads(line)
    if g["episode"] in ids and (
        g["episode"] not in latest or g["start"] > latest[g["episode"]]["start"]
    ):
        latest[g["episode"]] = g
census = json.loads((S / "census_old.json").read_text())
eng = create_engine(url)
with eng.connect() as conn:
    for ep in ids:
        got = m._row(conn, ep)
        if got is None:
            print(ep, "no row in the database")
            continue
        _id, ct, attrs = got
        g = latest[ep]
        old = m.row_keys(ct, m.old_summary(g["content"]))
        new = m.row_keys(ct, m.new_summary(g["content"]))
        print(
            ep,
            ct,
            "replies:",
            sum(1 for ln in (S / "lf_summaries_all.jsonl").open() if f'"{ep}"' in ln),
            "start",
            g["start"],
            "in census:",
            ep in census,
        )
        for k in sorted(set(old) | set(new) | {k for k in attrs if k.startswith("summary")}):
            have, o, n = attrs.get(k), old.get(k), new.get(k)

            def d(a, b):
                if a == b:
                    return "=="
                sa, sb = json.dumps(a, ensure_ascii=False), json.dumps(b, ensure_ascii=False)
                i = next(
                    (i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), min(len(sa), len(sb))
                )
                return f"differ at {i} (len {len(sa)} vs {len(sb)})"

            print(f"   {k}: row vs old {d(have, o)}; row vs new {d(have, n)}; old vs new {d(o, n)}")
