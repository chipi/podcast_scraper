"""0075's measurement base: apply 0072 then 0073 for real on a scratch clone of prod's rows (never
prod), so 0074 and 0075 measure on rows that carry them. Usage: apply_chain.py DB_URL"""

import sys
import time

from sqlalchemy import create_engine

from podcast_scraper.upgrade.migrations.m0072_published_names_completed import (
    PublishedNamesCompletedMigration,
)
from podcast_scraper.upgrade.migrations.m0073_voice_records_agree import (
    VoiceRecordsAgreeMigration,
)
from podcast_scraper.upgrade.rows import run_migration

engine = create_engine(sys.argv[1])
for migration in (PublishedNamesCompletedMigration(), VoiceRecordsAgreeMigration()):
    t0 = time.monotonic()
    outcome = run_migration(engine, migration)
    print(
        migration.id,
        "status",
        outcome.status,
        "kind",
        outcome.kind,
        "receipts",
        outcome.receipts,
        "verify",
        outcome.result.get("verify"),
        "seconds",
        round(time.monotonic() - t0, 1),
        flush=True,
    )
