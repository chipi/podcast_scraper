"""Every stored reply of one news item against its row: which one did the row come from?"""

import json
import sys
from pathlib import Path

from podcast_scraper.preprocessing.core import sanitize_summary
from podcast_scraper.schemas.summary_schema import parse_summary_output

S, ep = Path(sys.argv[1]), sys.argv[2]
have = json.loads((S / "snapshot_rows.json").read_text())[ep]["type_attrs"].get("summary")
print("row:", len(have), repr(have[:161]))
for line in (S / "lf_summaries_all.jsonl").read_text(encoding="utf-8").splitlines():
    g = json.loads(line)
    if g["episode"] != ep:
        continue
    san = sanitize_summary(g["content"])
    r = parse_summary_output(san, provider=None)
    b = r.schema.bullets if r.schema else []
    head = " ".join(b[:2])
    print(
        g["start"],
        g["trace_id"][:12],
        "len",
        len(g["content"]),
        "parse ok",
        r.success,
        "row==san",
        have == san,
        "row==b0b1",
        have == head,
        "row in san",
        have in san,
        "nbullets",
        len(b),
        "b0",
        repr(b[0][:80]) if b else None,
    )
