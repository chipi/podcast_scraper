"""0080's dry run on TEMPLATE copy of c_mv_b (apply rolled back, recorded).

Prints counts and message for §6's comparison with §4. Usage:
dry_run_0080.py DB_URL [--apply]. With --apply applies instead (undo proof,
on copy only)."""

import json
import sys
import time

from sqlalchemy import create_engine

from podcast_scraper.upgrade.migrations.m0080_host_names_guarded import HostNamesGuardedMigration
from podcast_scraper.upgrade.rows import run_migration

engine = create_engine(sys.argv[1])
apply = "--apply" in sys.argv[2:]
t0 = time.monotonic()
outcome = run_migration(engine, HostNamesGuardedMigration(), dry_run=not apply)
print("status", outcome.status, "kind", outcome.kind, "receipts", outcome.receipts)
print("items", len(outcome.item_ids), "seconds", round(time.monotonic() - t0, 1))
result = dict(outcome.result)
result.pop("item_ids", None)
print(json.dumps(result, indent=1, sort_keys=True, default=str))
