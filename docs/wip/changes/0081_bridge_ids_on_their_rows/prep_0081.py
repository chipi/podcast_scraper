"""Bring a TEMPLATE copy of c_mv_b to what 0081 follows: schema head, then 0078, 0079, 0080.

Usage: prep_0081.py DB_URL CORPUS_DIR COMMON_CHECKOUT. CORPUS_DIR is 0079's corpus (the rehearsal
files, as its record measured). Common's extensions are loaded through its entry-point shim
(``shim.py``): 0080 refuses without Common's ``turns_document_from_rows`` hook. A migration the copy
already holds is skipped. Prints each migration's status, receipts and verify message.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shim  # noqa: E402

url, corpus_dir, common = sys.argv[1], sys.argv[2], sys.argv[3]
print("extensions:", shim.load(common), flush=True)

from sqlalchemy import create_engine  # noqa: E402

from podcast_scraper.db.migrate import upgrade_corpus  # noqa: E402
from podcast_scraper.upgrade.migrations.m0078_news_items_source_title import (  # noqa: E402
    NewsItemsSourceTitleMigration,
)
from podcast_scraper.upgrade.migrations.m0079_operations_rows_from_files import (  # noqa: E402
    OperationsRowsFromFilesMigration,
)
from podcast_scraper.upgrade.migrations.m0080_host_names_guarded import (  # noqa: E402
    HostNamesGuardedMigration,
)
from podcast_scraper.upgrade.rows import DbStateStore, run_migration  # noqa: E402

print("schema:", upgrade_corpus(url), flush=True)
engine = create_engine(url)
for migration, options in (
    (NewsItemsSourceTitleMigration(), {}),
    (OperationsRowsFromFilesMigration(), {"corpus_dir": corpus_dir}),
    (HostNamesGuardedMigration(), {}),
):
    if migration.id in DbStateStore(engine).applied_migration_ids():
        print(migration.id, "applied already, skipped", flush=True)
        continue
    t0 = time.monotonic()
    out = run_migration(engine, migration, options=options)
    verify = (out.result or {}).get("verify", {})
    print(
        migration.id,
        out.status,
        "receipts",
        out.receipts,
        "verify",
        verify.get("ok"),
        verify.get("message"),
        f"{time.monotonic() - t0:.0f}s",
        flush=True,
    )
engine.dispose()
