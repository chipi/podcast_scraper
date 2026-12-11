"""For the news rows holding raw JSON: is the row the old sanitiser's output of the stored reply?"""

import json
import sys
from pathlib import Path

from podcast_scraper.preprocessing.core import sanitize_summary

S = Path(sys.argv[1])
rows = json.loads((S / "snapshot_rows.json").read_text())
detail = json.loads((S / "census_detail_old.json").read_text())
replies = {}
for line in (S / "lf_summaries_all.jsonl").read_text(encoding="utf-8").splitlines():
    g = json.loads(line)
    if g["episode"] in detail and g["trace_id"] == detail[g["episode"]]["trace_id"]:
        replies[g["episode"]] = g["content"]
for ep, d in sorted(detail.items()):
    have = (rows.get(ep) or {}).get("type_attrs", {}).get("summary")
    if not have or not have.lstrip().startswith("{"):
        continue
    san = sanitize_summary(replies[ep])
    print(
        ep,
        "row==sanitized:",
        have == san,
        "row==sanitized.strip:",
        have == san.strip(),
        "row==reply:",
        have == replies[ep],
        len(have),
        len(san),
    )
