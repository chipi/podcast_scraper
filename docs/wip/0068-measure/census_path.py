"""One summary path over every episode's latest stored reply; prints JSON {episode: bullets}.

Run once in the pre-fix tree (``old``: sanitize_summary on the reply, then parse) and once in the
fixed tree (``new``: parse_summary_reply). census_join.py compares the two.
"""

import json
import sys
from pathlib import Path
from typing import Any

which, src, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
latest: dict[Any, Any] = {}
for line in src.read_text(encoding="utf-8").splitlines():
    g = json.loads(line)
    if not g["episode"] or not isinstance(g["content"], str) or not g["content"].strip():
        continue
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


result = {}
for ep, g in latest.items():
    r = run(g["content"])
    result[ep] = {
        "trace_id": g["trace_id"],
        "start": g["start"],
        "ok": bool(r.success and r.schema),
        "bullets": r.schema.bullets if r.schema else None,
    }
out.write_text(json.dumps(result, ensure_ascii=False))
print(f"{which}: {len(result)} episodes, {sum(v['ok'] for v in result.values())} parsed")
