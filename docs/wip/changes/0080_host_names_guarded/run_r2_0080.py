"""run_r2_0080.py COMMON DB_URL [--apply]: 0080 Revision 2's real-code run on a TEMPLATE copy of
c_mv_b (step 4 of database's "go to code"). The turns hook is found as Common's tests find it:
Common's ``scripts/run_tests.py`` ``entry_point_shims`` writes a temporary dist-info declaring
Common's extensions, and Common's src goes on the path (record §4, condition 4). Installs nothing.

Prints the outcome, the counts, verify's message and the receipts per table. Without ``--apply`` it
is a dry run (rolled back, recorded); with it, it applies (on the copy only)."""

import json
import sys
import tempfile
import time
from pathlib import Path

common = Path(sys.argv[1]).resolve()
url = sys.argv[2]
apply = "--apply" in sys.argv[3:]
sys.path.insert(0, str(common / "scripts"))
from run_tests import entry_point_shims  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    for p in [*entry_point_shims([common], Path(d)), common / "src"]:
        sys.path.insert(0, str(p))
    from sqlalchemy import create_engine, text

    from podcast_scraper import stage_hooks
    from podcast_scraper.upgrade.migrations.m0080_host_names_guarded import (
        HostNamesGuardedMigration,
    )
    from podcast_scraper.upgrade.rows import run_migration

    print("turns hook provided:", stage_hooks.provides_turns_document_from_rows())
    engine = create_engine(url)
    t0 = time.monotonic()
    out = run_migration(engine, HostNamesGuardedMigration(), dry_run=not apply)
    print("status", out.status, "kind", out.kind, "receipts", out.receipts)
    print("items", len(out.item_ids), "seconds", round(time.monotonic() - t0, 1))
    result = dict(out.result)
    result.pop("item_ids", None)
    print(json.dumps(result, indent=1, sort_keys=True, default=str))
    with engine.connect() as c:
        for table, n in c.execute(
            text(
                "select target_table, count(*) from corpus.migration_receipts where run_id=:r"
                " group by 1 order by 2 desc"
            ),
            {"r": out.run_id},
        ).all():
            print(f"receipts {table} {n}")
