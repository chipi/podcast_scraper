"""Full parse output (title, bullets, status, raw_text) of one path for the census's changed items.

Run in the pre-fix tree with ``old`` and in the fixed tree with ``new``; writes
census_detail_<which>.json, keyed by natural id.
"""

import json
import sys
from pathlib import Path
from typing import Any

which, S = sys.argv[1], Path(sys.argv[2])
changed = {c["episode"] for c in json.loads((S / "census_changed.json").read_text())}
latest: dict[Any, Any] = {}
for line in (S / "lf_summaries_all.jsonl").read_text(encoding="utf-8").splitlines():
    g = json.loads(line)
    if g["episode"] in changed:
        prev = latest.get(g["episode"])
        if prev is None or g["start"] > prev["start"]:
            latest[g["episode"]] = g

if which == "old":
    from podcast_scraper.preprocessing.core import sanitize_summary
    from podcast_scraper.schemas.summary_schema import parse_summary_output

    def run(text):
        return parse_summary_output(sanitize_summary(text), provider=None)

else:
    from podcast_scraper.workflow.metadata_generation import parse_summary_reply

    def run(text):
        return parse_summary_reply(text, provider=None)


out = {}
for ep, g in latest.items():
    r = run(g["content"])
    s = r.schema
    out[ep] = {
        "trace_id": g["trace_id"],
        "success": r.success,
        "title": s.title if s else None,
        "bullets": s.bullets if s else None,
        "status": s.status if s else None,
        "raw_text": s.raw_text if s else None,
    }
(S / f"census_detail_{which}.json").write_text(json.dumps(out, ensure_ascii=False))
print(f"{which}: {len(out)} items")
