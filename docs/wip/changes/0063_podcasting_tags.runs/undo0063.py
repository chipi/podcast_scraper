"""0063 on the gate copy: a committed apply, a second apply, the undo, then the ledger, the counts
and a digest of every row 0063 can write, so the undo's restore is checked against the before."""

import hashlib
import sys

from sqlalchemy import text

from podcast_scraper.upgrade.migrations.m0063_podcasting_tags import PodcastingTagsMigration
from podcast_scraper.upgrade.rows import (
    DbStateStore,
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
)

SNAP = sys.argv[1]
MID = PodcastingTagsMigration().id
OPTS = {"feed_snapshot": SNAP}
engine = migrator_engine()


def digest(c):
    h = hashlib.sha256()
    for row in c.execute(
        text(
            "select source_id, natural_id, type_attrs::text from corpus.sources "
            "where natural_id like 'podcast:%' order by source_id"
        )
    ):
        h.update(repr(tuple(row)).encode())
    for row in c.execute(
        text(
            "select i.item_id, i.natural_id, i.slug, i.external_item_id, i.served, "
            "i.type_attrs::text, i.source_attrs::text from corpus.content_items i "
            "join corpus.sources s using (source_id) where s.natural_id like 'podcast:%' "
            "order by i.item_id"
        )
    ):
        h.update(repr(tuple(row)).encode())
    return h.hexdigest()


def state(label):
    with engine.connect() as c:
        items = c.execute(
            text(
                "select count(*), count(*) filter (where i.type_attrs ? 'podcast_ns') "
                "from corpus.content_items i join corpus.sources s using (source_id) "
                "where s.natural_id like 'podcast:%'"
            )
        ).one()
        feeds = c.execute(
            text(
                "select count(*) filter (where type_attrs ? 'feed_podcast_ns') from corpus.sources "
                "where natural_id like 'podcast:%'"
            )
        ).scalar_one()
        rec = c.execute(text("select count(*) from corpus.migration_receipts")).scalar_one()
        led = c.execute(
            text("select status, last_run_id from corpus.corpus_migrations where natural_id=:n"),
            {"n": MID},
        ).all()
        d = digest(c)
    pending = MID not in DbStateStore(engine).applied_migration_ids()
    print(
        f"STATE {label}: podcast items {items[0]}, with podcast_ns {items[1]}, sources with "
        f"feed_podcast_ns {feeds}, receipts {rec}, ledger {led}, pending {pending}, digest {d[:16]}"
    )
    return d


before = state("before")
first = run_migration(engine, PodcastingTagsMigration(), options=OPTS)
print(f"APPLY 1: run {first.run_id} {first.kind} {first.status} receipts {first.receipts}")
print(f"APPLY 1 counts: {first.result.get('counts')}")
print(f"APPLY 1 verify: {first.result.get('verify')}")
state("after apply 1")
try:
    second = run_migration(engine, PodcastingTagsMigration(), options=OPTS)
    print(f"APPLY 2: NOT REFUSED: run {second.run_id} {second.status} receipts {second.receipts}")
except RowsRefused as exc:
    print(f"APPLY 2: RowsRefused: {exc}")
state("after apply 2")
undo = undo_migration(engine, MID)
r = undo.result
print(
    f"UNDO: run {undo.run_id} {undo.kind} {undo.status} restored {r['restored']} kept {r['kept']}"
)
after = state("after undo")
print(f"RESTORED EQUALS BEFORE: {after == before}")
with engine.connect() as c:
    print(
        "RECEIPTS by run:",
        c.execute(
            text(
                "select r.run_id, m.kind, count(*) from corpus.migration_receipts r "
                "join corpus.migration_runs m using (run_id) group by 1, 2 order by 1"
            )
        ).all(),
    )
