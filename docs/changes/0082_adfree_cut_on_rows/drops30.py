"""Per planned episode, from 0030's in-memory plan: the dropped ad-free segment indices (row seq),
the number of ad-free segments, the files it would write, and the KG node ids it removes.

Usage (with the Common extension loaded): drops30.py CORPUS PLAN_JSON OUT_JSON
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from podcast_scraper.upgrade.registry import get_migrations


def main() -> None:
    root, plan_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    plan = json.loads(plan_path.read_text())
    mig = next(m for m in get_migrations() if m.id == "0030_adfree_cut_resynced")
    mod: Any = sys.modules[type(mig).__module__]
    cap: Dict[str, List[Any]] = {}
    orig_q = mod._Episode._quotes

    def spy_q(self: Any, name: Any, old: Any, new: Any, fmap: Any, dropped: Any, rows: Any) -> Any:
        cap["dropped"] = list(dropped)
        return orig_q(self, name, old, new, fmap, dropped, rows)

    mod._Episode._quotes = spy_q
    res: Dict[str, Dict[str, Any]] = {}
    for e in plan["episodes"]:
        cap.clear()
        meta = root / e["meta"]
        ep = mod._Episode(meta)
        ep.plan()
        base = str(meta)[: -len(".metadata.json")].replace("/metadata/", "/transcripts/")
        rows = json.loads(Path(base + ".adfree.segments.json").read_text(encoding="utf-8"))
        rows = rows if isinstance(rows, list) else rows.get("segments")
        starts = {int(r["char_start"]): i for i, r in enumerate(rows)}
        kg_path = Path(str(meta)[: -len(".metadata.json")] + ".kg.json")
        kg_before = json.loads(kg_path.read_text(encoding="utf-8"))
        kg_after = next((v for p, v in ep.json_files.items() if str(p).endswith(".kg.json")), None)
        removed: List[Any] = []
        if kg_after is not None:
            after_ids = {n.get("id") for n in kg_after.get("nodes") or []}
            removed = [
                n.get("id") for n in kg_before.get("nodes") or [] if n.get("id") not in after_ids
            ]
        written = list(ep.json_files) + list(ep.text_files)
        res[e["meta"]] = {
            "dropped_seq": sorted(starts[a] for a, _ in cap["dropped"]),
            "n_rows": len(rows),
            "writes": sorted({str(p).split("/")[-1].split(".", 1)[-1] for p in written}),
            "kg_removed": removed,
        }
    out.write_text(json.dumps(res, indent=0))
    dropped = sum(len(v["dropped_seq"]) for v in res.values())
    print(
        "episodes",
        len(res),
        "dropped",
        dropped,
        "kg_removed",
        sum(len(v["kg_removed"]) for v in res.values()),
    )


if __name__ == "__main__":
    main()
