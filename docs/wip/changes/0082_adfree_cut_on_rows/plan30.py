"""0030's own plan on a corpus, read-only: the episodes it would rewrite, its totals, its
refusals, and per-episode counts."""

import collections
import json
import sys
from pathlib import Path

from podcast_scraper.upgrade.registry import get_migrations

root = Path(sys.argv[1])
out = Path(sys.argv[2])
mig = next(m for m in get_migrations() if m.id == "0030_adfree_cut_resynced")
eps, totals, refused = mig._scan(root)
rows = [{"meta": str(e.meta.relative_to(root)), "counts": dict(e.counts)} for e in eps]
out.write_text(
    json.dumps(
        {"totals": dict(totals), "refused": [str(r) for r in refused], "episodes": rows}, indent=1
    )
)
print("episodes", len(eps), "refused", len(refused))
print("totals", dict(totals))
print(
    "by run month", sorted(collections.Counter(r["meta"].split("_")[-1][:6] for r in rows).items())
)
