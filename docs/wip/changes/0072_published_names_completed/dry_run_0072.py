"""0072's dry run (the apply, rolled back, recorded as a dry_run run) on a clone of prod's rows;
prints its counts and message for §4's comparison. Usage: dry_run_0072.py DB_URL"""

import json
import sys
import time

from sqlalchemy import create_engine

from podcast_scraper.upgrade.migrations.m0072_published_names_completed import (
    PublishedNamesCompletedMigration,
)
from podcast_scraper.upgrade.rows import run_migration

engine = create_engine(sys.argv[1])
t0 = time.monotonic()
outcome = run_migration(engine, PublishedNamesCompletedMigration(), dry_run=True)
print("status", outcome.status, "kind", outcome.kind, "receipts", outcome.receipts)
print("items", len(outcome.item_ids), "seconds", round(time.monotonic() - t0, 1))
print(json.dumps(outcome.result, indent=1, sort_keys=True, default=str))
