"""0075's dry run on the chain clone (0072, 0073 and 0074 applied; never prod), rolled back: the
counts and verify to set against §4's prediction. Usage: dry_run_0075.py DB_URL"""

import json
import sys
import time

from sqlalchemy import create_engine

from podcast_scraper.upgrade.migrations.m0075_insight_voice_flags import (
    InsightVoiceFlagsMigration,
)
from podcast_scraper.upgrade.rows import run_migration

# The container's 64 MB /dev/shm refuses a parallel hash of the corpus (ingestion's 0074 run).
engine = create_engine(
    sys.argv[1], connect_args={"options": "-c max_parallel_workers_per_gather=0"}
)
t0 = time.monotonic()
outcome = run_migration(engine, InsightVoiceFlagsMigration(), dry_run=True)
print(
    json.dumps(
        {
            "status": outcome.status,
            "kind": outcome.kind,
            "receipts": outcome.receipts,
            "items": len(outcome.item_ids or ()),
            "counts": outcome.result.get("counts"),
            "verify": outcome.result.get("verify"),
            "message": outcome.result.get("message"),
            "seconds": round(time.monotonic() - t0, 1),
        },
        indent=2,
        default=str,
    ),
    flush=True,
)
