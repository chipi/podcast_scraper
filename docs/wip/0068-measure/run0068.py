"""One step of 0068 on m0068_measure, through rows.run_migration / undo_migration as 0063's step 7
did (regime None: the shipped outcome exists only after step 8).

    run0068.py apply|dry|undo
Prints one line: the outcome, or the refusal's type and message. Exit 0 on either; 2 on any
other failure.
"""

import sys

from sqlalchemy import create_engine

from podcast_scraper.upgrade import rows
from podcast_scraper.upgrade.migrations.m0068_summaries_from_stored_replies import (
    SummariesFromStoredRepliesMigration,
)

URL = "postgresql+psycopg://podcast:podcast@127.0.0.1:32784/m0068_measure"
SNAP = "/home/marko/.local/share/closelistening/0068-reply-snapshot"
step = sys.argv[1]
engine = create_engine(URL)
try:
    if step == "undo":
        out = rows.undo_migration(engine, SummariesFromStoredRepliesMigration.id)
    else:
        out = rows.run_migration(
            engine,
            SummariesFromStoredRepliesMigration(),
            dry_run=(step == "dry"),
            options={"reply_snapshot": SNAP},
        )
    counts = out.result.get("counts") if isinstance(out.result, dict) else None
    print(
        f"{step}: run {out.run_id} {out.kind} {out.status}; receipts {out.receipts}; "
        f"items {len(out.item_ids)}; counts {counts}"
    )
except (rows.RowsRefused, rows.UndoRefused, rows.VerifyFailed) as exc:
    print(f"{step}: {type(exc).__name__}: {exc}")
except Exception as exc:  # noqa: BLE001 - any other failure stops the measure
    print(f"{step}: FAILED {type(exc).__name__}: {exc}")
    sys.exit(2)
finally:
    engine.dispose()
