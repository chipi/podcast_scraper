"""0080: which predicted demotions are known hosts (database, 2026-12-12).

Read-only. Usage: known_hosts.py DB_URL PREDICT_EXACT_V1_OUT (first exact
prediction with 0072's demotions). Rule: known_hosts_rule.py. Prints per
demotion the sources, then counts with and without context sidecar."""

import re
import sys
from pathlib import Path
from typing import List

from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).parent))
from known_hosts_rule import known, same_person  # noqa: E402

engine = create_engine(sys.argv[1])
demoted: List[tuple] = []
inside = False
for line in open(sys.argv[2], encoding="utf-8"):
    if line.startswith("[demoted]"):
        inside = True
        continue
    if inside and not line.startswith("  "):
        break
    if inside:
        m = re.match(r"\s+(\d+) (.+) (host|guest)->mentioned", line)
        assert m is not None
        demoted.append((int(m.group(1)), m.group(2)))
with_ctx = without_ctx = 0
with engine.connect() as c:
    c.execute(text("set transaction read only"))
    for item, name in demoted:
        side: dict = dict(
            c.execute(
                text(
                    "select kind, body from corpus.item_sidecars where item_id=:i"
                    " and kind in ('speaker_diagnostics','context')"
                ),
                {"i": item},
            ).all()
        )
        srcs = known(side.get("speaker_diagnostics") or {}, side.get("context") or {})
        hit = sorted(k for k, names in srcs.items() if any(same_person(name, x) for x in names))
        diag_hit = [k for k in hit if k != "context.basic.hosts"]
        with_ctx += bool(hit)
        without_ctx += bool(diag_hit)
        print(f"{item:5} {name:24} {'KNOWN' if hit else 'not known':9} {hit}")
print(
    f"demotions {len(demoted)}: known host {with_ctx} (diagnostics sources only: {without_ctx});"
    f" not known {len(demoted) - with_ctx}"
)
