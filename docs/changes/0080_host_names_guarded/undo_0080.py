"""0080's undo proof. Usage: undo_0080.py COPY_URL BASE_URL LIST_JSON.

Undoes 0080 on COPY (TEMPLATE copy of BASE with 0080 applied), compares
every table 0080 writes (listed items only) vs BASE (read-only): row count
and md5 of rows as jsonb in key order. Also whole-table row counts for same
tables. Prints EQUAL/DIFFERS per table and UNDO line. [--compare-only]"""

import json
import sys

from sqlalchemy import create_engine, text

from podcast_scraper.upgrade.migrations.m0080_host_names_guarded import MIGRATION_ID
from podcast_scraper.upgrade.rows import undo_migration

copy, base = create_engine(sys.argv[1]), create_engine(sys.argv[2])
eps = sorted({v[0] for v in json.load(open(sys.argv[3], encoding="utf-8"))["voices"]})
TABLES = {
    "segments": "item_id, document_id, seq",
    "documents": "document_id",
    "evidence": "evidence_id",
    "search_chunks": "chunk_id",
    "insights": "insight_id",
    "insight_attribution": "insight_id, person_id",
    "item_nodes": "item_id, entity_id",
    "person_roles": "item_id, person_id, role",
    "item_entities": "item_id, entity_id, role",
    "item_sidecars": "item_id, kind",
    "content_items": "item_id",
}
if "--compare-only" not in sys.argv:
    print("undo:", undo_migration(copy, MIGRATION_ID))


def digest(engine):
    out = {}
    with engine.connect() as c:
        items = (
            c.execute(
                text(
                    "select item_id from corpus.content_items where "
                    "served=1 and natural_id = any(:e)"
                ),
                {"e": eps},
            )
            .scalars()
            .all()
        )
        for t, key in TABLES.items():
            row = c.execute(
                text(
                    f"select count(*), md5(coalesce("
                    f"string_agg(to_jsonb(x)::text, '|' order by {key}), "  # nosec B608
                    f"'')) from corpus.{t} x where item_id = any(:i)"
                ),
                {"i": items},
            ).one()
            total = c.execute(text(f"select count(*) from corpus.{t}")).scalar()  # nosec B608
            out[t] = (row[0], row[1], total)
        out["entities"] = (c.execute(text("select count(*) from corpus.entities")).scalar(), "", 0)
    return out


a, b = digest(copy), digest(base)
bad = 0
for t in list(TABLES) + ["entities"]:
    same = a[t] == b[t]
    bad += not same
    print(f"{'EQUAL  ' if same else 'DIFFERS'} {t:20} copy {a[t]} base {b[t]}")
exact_str = "EXACT" if not bad else "NOT EXACT"
equal_count = len(TABLES) + 1 - bad
total_count = len(TABLES) + 1
print(f"UNDO {exact_str}: {equal_count} of {total_count} tables equal")
