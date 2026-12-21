"""0075 on a scratch clone (never prod): ``apply`` (for real, its verify), ``again`` (a second
apply, which the framework refuses), ``undo``. Usage: run_0075.py DB_URL apply|again|undo"""

import json
import sys
import time

from sqlalchemy import create_engine

from podcast_scraper.upgrade.migrations.m0075_insight_voice_flags import (
    InsightVoiceFlagsMigration,
    MIGRATION_ID,
)
from podcast_scraper.upgrade.rows import RowsRefused, run_migration, undo_migration

engine = create_engine(
    sys.argv[1], connect_args={"options": "-c max_parallel_workers_per_gather=0"}
)
step = sys.argv[2]
t0 = time.monotonic()
if step == "undo":
    print("undo", undo_migration(engine, MIGRATION_ID), flush=True)
else:
    try:
        out = run_migration(engine, InsightVoiceFlagsMigration())
    except RowsRefused as refused:
        print(step, "refused:", refused, flush=True)
    else:
        print(
            step,
            json.dumps(
                {
                    "status": out.status,
                    "receipts": out.receipts,
                    "items": len(out.item_ids or ()),
                    "counts": out.result.get("counts"),
                    "verify": out.result.get("verify"),
                },
                default=str,
            ),
            flush=True,
        )
print(step, "seconds", round(time.monotonic() - t0, 1), flush=True)
