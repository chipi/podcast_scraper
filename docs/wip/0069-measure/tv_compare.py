"""tv_compare.py <before.json> <after.json>: the top 20 trending topics before and after, as a
Markdown table, with each topic's rank, trend score and total on both sides."""

import json
import sys
from typing import Any, Dict, Tuple

before = json.load(open(sys.argv[1], encoding="utf-8"))["top"]
after = json.load(open(sys.argv[2], encoding="utf-8"))["top"]
rank_b: Dict[str, Tuple[int, Dict[str, Any]]] = {
    r["topic_id"]: (i + 1, r) for i, r in enumerate(before)
}
rank_a: Dict[str, Tuple[int, Dict[str, Any]]] = {
    r["topic_id"]: (i + 1, r) for i, r in enumerate(after)
}
ids = []
for r in before[:20] + after[:20]:
    if r["topic_id"] not in ids:
        ids.append(r["topic_id"])
print(
    "| Topic | Rank before | Rank after | Score before | Score after"
    " | Total before | Total after |"
)
print("|---|---|---|---|---|---|---|")
for tid in ids:
    rb, b = rank_b.get(tid, (0, {}))
    ra, a = rank_a.get(tid, (0, {}))
    label = (a or b).get("label") or tid
    print(
        f"| {label} | {rb or '>40'} | {ra or '>40'} | {b.get('trend_score', '')} |"
        f" {a.get('trend_score', '')} | {b.get('total', '')} | {a.get('total', '')} |"
    )
same = [r["topic_id"] for r in before[:20]] == [r["topic_id"] for r in after[:20]]
print(f"\ntop 20 identical in order: {same}")
