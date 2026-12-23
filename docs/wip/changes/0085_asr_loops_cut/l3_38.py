"""L3 baseline for 0085: of the mid-episode loops (Eval's final rule, at_frac < 0.95), how many
windows have an overlapping `untranscribed_speech` entry in the item's asr sidecar. Read-only.

    python l3_38.py out28
"""

import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

out = Path(sys.argv[1])
loops = {
    r["item_id"]: r
    for r in map(json.loads, (out / "loops15.jsonl").read_text(encoding="utf-8").splitlines())
}
gi = {
    r["item_id"]: r
    for r in map(json.loads, (out / "gi_overlap.jsonl").read_text(encoding="utf-8").splitlines())
}
ids = json.loads((out / "final_ids.json").read_text(encoding="utf-8"))
mid = [i for i in ids if loops[i]["at_frac"] < 0.95]
engine = create_engine(ro38.url())
covered, rows = 0, []
with engine.connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    for i in mid:
        body = conn.execute(
            text("SELECT body FROM corpus.item_sidecars WHERE item_id = :i AND kind = 'asr'"),
            {"i": i},
        ).scalar_one_or_none()
        entries = (body or {}).get("untranscribed_speech") or []
        a, b = gi[i]["start_s"], gi[i]["end_s"]
        hit = [e for e in entries if e.get("start", 0) < b and e.get("end", 0) > a]
        covered += bool(hit)
        rows.append((i, a, b, len(entries), len(hit)))
    conn.rollback()
for r in rows:
    print("item %d window %.1f-%.1f s: entries %d, overlapping %d" % r)
print(f"mid loops {len(mid)}; with an overlapping entry {covered}; without {len(mid) - covered}")
