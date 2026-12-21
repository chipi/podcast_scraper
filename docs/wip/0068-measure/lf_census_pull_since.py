"""Runs on the mini (python3 - < this, after loading ~/podcast-langfuse-prod.env in the env).

Read-only GETs on Langfuse podcast-prod: every `summarization` generation's output, with its
trace's name (`episode <natural id>`). Writes JSON lines to stdout: trace_id, start, episode,
content. Census (b) for batch 3 item 9 finding 3 (operator's D1, 2026-12-10).
"""

import base64
import json
import os
import sys
import time
import urllib.request

LF = "http://127.0.0.1:4000"
AUTH = (
    "Basic "
    + base64.b64encode(
        f"{os.environ['LANGFUSE_PUBLIC_KEY']}:{os.environ['LANGFUSE_SECRET_KEY']}".encode()
    ).decode()
)


def get(path):
    for attempt in range(5):
        try:
            req = urllib.request.Request(LF + path, headers={"Authorization": AUTH})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # transient: retry, then fail loudly
            if attempt == 4:
                raise
            print(f"retry {path[:80]}: {e}", file=sys.stderr)
            time.sleep(2 * (attempt + 1))


SINCE = "2026-12-10T22:00:00Z"
trace_names = {}
page = 1
while True:
    d = get(f"/api/public/traces?limit=100&page={page}&fromTimestamp=2026-12-10T00:00:00Z")
    for t in d["data"]:
        trace_names[t["id"]] = t.get("name") or ""
    if page >= d["meta"]["totalPages"]:
        break
    page += 1
print(f"traces: {len(trace_names)}", file=sys.stderr)

n = 0
page = 1
while True:
    d = get(
        "/api/public/observations?type=GENERATION&name=summarization&limit=100"
        f"&page={page}&fromStartTime={SINCE}"
    )
    for o in d["data"]:
        out = o.get("output")
        content = out.get("content") if isinstance(out, dict) else out
        name = trace_names.get(o["traceId"], "")
        print(
            json.dumps(
                {
                    "trace_id": o["traceId"],
                    "start": o["startTime"],
                    "episode": name[len("episode ") :] if name.startswith("episode ") else None,
                    "trace_name": name,
                    "content": content,
                },
                ensure_ascii=False,
            )
        )
        n += 1
    if page >= d["meta"]["totalPages"]:
        break
    page += 1
print(f"generations: {n}", file=sys.stderr)
