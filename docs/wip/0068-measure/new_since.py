"""Which of the 54 items' replies were stored after the 2026-12-10 pull
(in lf_summaries_since.jsonl)."""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

S = Path(sys.argv[1])
pred = json.loads((S / "predict_0068.json").read_text())
detail = json.loads((S / "census_detail_old.json").read_text())
since = {
    json.loads(line)["trace_id"]
    for line in (S / "lf_summaries_since.jsonl").read_text().splitlines()
}
first = {
    json.loads(line)["episode"] for line in (S / "lf_summaries.jsonl").read_text().splitlines()
}
rows = json.loads((S / "snapshot_rows.json").read_text())
c: Counter[Any] = Counter()
for ep, ct in pred["in"]:
    new_reply = detail[ep]["trace_id"] in since
    kind = (
        ct
        if ct == "podcast_episode"
        else (
            "news raw" if rows[ep]["type_attrs"]["summary"].lstrip().startswith("{") else "news cut"
        )
    )
    c[
        (
            kind,
            "reply since 12-10 pull" if new_reply else "reply in 12-10 pull",
            "item in 12-10 pull" if ep in first else "item new",
        )
    ] += 1
for k, v in sorted(c.items()):
    print(v, k)
