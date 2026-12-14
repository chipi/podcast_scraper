"""turns_before_diff.py COMMON READ_URL ITEM...: read-only. For each item, the turns hook's build
over its rows as they stand against its stored turns body: the top-level keys that differ, then
per turn the keys that differ (first 5 turns that differ), so a "turns before" verify failure can
be read."""

import json
import sys
import tempfile
from pathlib import Path

common = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(common / "scripts"))
from run_tests import entry_point_shims  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    for p in [*entry_point_shims([common], Path(d)), common / "src"]:
        sys.path.insert(0, str(p))
    from sqlalchemy import create_engine, text

    from podcast_scraper.upgrade.migrations.m0080_host_names_guarded import (
        HostNamesGuardedMigration as M,
    )

    eng = create_engine(sys.argv[2])
    with eng.connect() as c:
        c.execute(text("set transaction read only"))
        for item in map(int, sys.argv[3:]):
            built, how = M._built(c, item)
            stored = M._stored_turns(c, item)
            print(f"== item {item} how={how} built={built is not None} stored={stored is not None}")
            if built is None or stored is None:
                continue
            for k in sorted(set(built) | set(stored)):
                if k != "turns" and built.get(k) != stored.get(k):
                    print(f"  top {k}: built  {json.dumps(built.get(k), sort_keys=True)}")
                    print(f"  top {k}: stored {json.dumps(stored.get(k), sort_keys=True)}")
            bt, st = built.get("turns") or [], stored.get("turns") or []
            print(f"  turns built {len(bt)} stored {len(st)}")
            shown = 0
            for n, (a, b) in enumerate(zip(bt, st)):
                keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
                if keys and shown < 5:
                    shown += 1
                    print(f"  turn {n} differs {keys}")
                    for k in keys[:3]:
                        print(f"    {k}: built {json.dumps(a.get(k))[:90]}")
                        print(f"    {k}: stored {json.dumps(b.get(k))[:90]}")
