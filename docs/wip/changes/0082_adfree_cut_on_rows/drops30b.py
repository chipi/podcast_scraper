"""As drops30.py, plus the new ad-free text's sha256 and each moved quote's new offsets by id."""

import hashlib
import json
import sys
from pathlib import Path

from podcast_scraper.upgrade.registry import get_migrations

root, prev, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
res = json.loads(prev.read_text())
mig = next(m for m in get_migrations() if m.id == "0030_adfree_cut_resynced")
mod = sys.modules[type(mig).__module__]
for meta_rel, v in res.items():
    meta = root / meta_rel
    ep = mod._Episode(meta)
    ep.plan()
    txt = next(t for p, t in ep.text_files.items() if str(p).endswith(".adfree.txt"))
    v["new_sha"] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    v["new_len"] = len(txt)
    gi = next((g for p, g in ep.json_files.items() if str(p).endswith(".gi.json")), None)
    v["quotes"] = {}
    if gi is not None:
        for n in gi.get("nodes") or []:
            if n.get("type") == "Quote":
                pr = n.get("properties") or {}
                v["quotes"][n["id"]] = [pr.get("char_start"), pr.get("char_end"), pr.get("text")]
out.write_text(json.dumps(res))
print("episodes", len(res), "with gi", sum(1 for v in res.values() if v["quotes"]))
