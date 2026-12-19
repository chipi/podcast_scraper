"""Do two applies of 0082 leave the same rows once updated_at is left out? On c_m0082 (applied):
undo, apply, digest; undo, apply, digest; compare. Digests only, no text."""

import json
import sys
from pathlib import Path

# 0081 wrote the loader for Common's entry points; 0082 reuses it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "0081_bridge_ids_on_their_rows"))
import shim  # noqa: E402

print("extensions:", shim.load(sys.argv[2]), flush=True)
from sqlalchemy import create_engine, text  # noqa: E402

from podcast_scraper.upgrade import rows  # noqa: E402
from podcast_scraper.upgrade.migrations import m0082_adfree_cut_on_rows as m  # noqa: E402

eng = create_engine(sys.argv[1])
NATURALS = sorted(r["item"] for r in json.loads(m.LIST_FILE.read_text())["items"])
ORDER = {
    "documents": "document_id",
    "item_sidecars": "item_id, kind",
    "segments": "item_id, document_id, seq",
}


def digest() -> dict:
    out = {}
    with eng.connect() as c:
        ids = [
            r[0]
            for r in c.execute(
                text("SELECT item_id FROM corpus.content_items WHERE natural_id = ANY(:n)"),
                {"n": NATURALS},
            )
        ]
        for t, o in ORDER.items():
            out[t] = c.execute(
                text(
                    "SELECT md5(coalesce(string_agg("
                    f"md5((to_jsonb(t) - 'updated_at')::text), '' ORDER BY {o}), ''))"
                    f" FROM corpus.{t} t WHERE item_id = ANY(:i)"
                ),
                {"i": ids},
            ).scalar_one()
    return out


rows.undo_migration(eng, m.MIGRATION_ID)
rows.run_migration(eng, m.AdfreeCutOnRowsMigration(), options={})
a = digest()
rows.undo_migration(eng, m.MIGRATION_ID)
rows.run_migration(eng, m.AdfreeCutOnRowsMigration(), options={})
b = digest()
print("equal without updated_at:", {t: a[t] == b[t] for t in a}, flush=True)
print("REAPPLY-CHECK: DONE", flush=True)
