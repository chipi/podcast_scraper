"""role_of.py <db> <frozen.json> <out.json>: replay NEW roster on episodes.

Replays new_roster.py + new_split_voices.py on each listed episode from rows
(read-only), writes list with new_role (role new roster gives voice; None for
unnamed) and old_role (OLD roster's). Refuses (exit 1) when replayed name
differs from entry's new/old."""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import rows_replay as rp  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402

S = Path(__file__).resolve().parents[1]
db, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
entries = json.loads(Path(src).read_text(encoding="utf-8"))
items = {e["item_id"] for e in entries}
old = rp.rr.load_variant(
    rp.rr._variant_arg(
        [f"roster={S}/rev3/old_roster.py", f"split_voices={S}/rowsmig/old_split_voices.py"]
    )
)
new = rp.rr.load_variant(
    rp.rr._variant_arg(
        [f"roster={S}/rowsmig/new_roster.py", f"split_voices={S}/rowsmig/new_split_voices.py"]
    )
)
eng = create_engine(f"postgresql://podcast:podcast@127.0.0.1:32784/{db}")
res = {}
with eng.connect() as conn:
    conn.execute(text("set transaction read only"))
    for ep, r, _cur in rp.episodes(conn, None):
        if r["item_id"] in items:
            res[r["item_id"]] = (
                rp.rr.replay(old["roster"], ep).by_voice,
                rp.rr.replay(new["roster"], ep).by_voice,
            )
bad = 0
for e in entries:
    xo, yo = res[e["item_id"]][0].get(e["voice"]), res[e["item_id"]][1].get(e["voice"])
    xn = xo.name if xo and xo.named else None
    yn = yo.name if yo and yo.named else None
    if (xn, yn) != (e["old"], e["new"]):
        bad += 1
        print(
            f"MISMATCH {e['item_id']} {e['voice']}: "
            f"replay {xn!r}->{yn!r}, list {e['old']!r}->{e['new']!r}"
        )
    e["old_role"] = xo.role if xn else None
    e["new_role"] = yo.role if yn else None
Path(dst).write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")

print(
    "entries:",
    len(entries),
    "| mismatches:",
    bad,
    "| new roles:",
    dict(Counter(e["new_role"] for e in entries)),
    "| old roles:",
    dict(Counter(e["old_role"] for e in entries)),
)
sys.exit(1 if bad else 0)
