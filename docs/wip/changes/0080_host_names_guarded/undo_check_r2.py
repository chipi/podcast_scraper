"""undo_check_r2.py APPLIED_URL REFERENCE_URL: 0080's undo on the applied copy (step-8 condition 2),
then each table the receipts touched compared with the reference (c_mv_b, read-only): row count
and an order-free content hash (md5 over the sorted md5 of each row's text). Also the 57 turns
sidecars and the 18 file-era digests, read back. Exits 0 only if every table matches."""

import sys

from sqlalchemy import create_engine, text

from podcast_scraper.upgrade.rows import undo_migration

applied, reference = create_engine(sys.argv[1]), create_engine(sys.argv[2])
EIGHTEEN = (273, 274, 276, 277, 280, 282, 285, 298, 300, 313, 1176, 1261, 2040, 3114, 3121, 3179,
            3193, 6320)  # fmt: skip

with applied.connect() as c:
    tables = [
        r[0]
        for r in c.execute(
            text(
                "select distinct target_table from corpus.migration_receipts where migration_id ="
                " (select migration_id from corpus.corpus_migrations"
                " where natural_id='0080_host_names_guarded') order by 1"
            )
        )
    ]
print("tables the receipts touch:", tables)
out = undo_migration(applied, "0080_host_names_guarded")
print("undo status", out.status, "kind", out.kind, "receipts", out.receipts)


KNOWN = {"content_items", "documents", "evidence", "insight_attribution", "insights",
         "item_entities", "item_nodes", "item_sidecars", "person_roles", "search_chunks",
         "segments"}  # fmt: skip


def digest(engine, table: str):
    if table not in KNOWN:
        raise SystemExit(f"unexpected receipts table {table!r}")
    sql = (
        "select count(*), md5(coalesce(string_agg(h, '' order by h), ''))"
        f" from (select md5(t::text) h from corpus.{table} t) x"  # nosec B608: a KNOWN name
    )
    with engine.connect() as c:
        c.execute(text("set transaction read only"))
        return tuple(c.execute(text(sql)).one())


ok = True
for table in tables:
    a, r = digest(applied, table), digest(reference, table)
    same = a == r
    ok &= same
    word = "EQUAL" if same else "DIFFERS"
    print(f"{word} {table}: rows {a[0]} / {r[0]}, md5 {a[1][:12]} / {r[1][:12]}")

q = (
    "select item_id, md5(body::text), body->'source'->>'segments_sha256' from corpus.item_sidecars"
    " where kind='turns' and item_id = any(:i) order by 1"
)
with applied.connect() as c, reference.connect() as d:
    items = [
        r[0]
        for r in c.execute(
            text(
                "select distinct (target_key->>0)::bigint from corpus.migration_receipts"
                " where target_table='item_sidecars' and target_key->>1='turns'"
            )
        )
    ]
    a = c.execute(text(q), {"i": items}).all()
    r = d.execute(text(q), {"i": items}).all()
    print(f"turns sidecars in the receipts: {len(items)}; equal to the reference: {a == r}")
    a18 = c.execute(text(q), {"i": list(EIGHTEEN)}).all()
    print(f"the 18 digests after undo, non-null: {sum(1 for x in a18 if x[2])} of {len(a18)}")
    ok &= a == r
print("UNDO CHECK:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
