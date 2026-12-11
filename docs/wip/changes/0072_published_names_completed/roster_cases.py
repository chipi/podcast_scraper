"""The roster of each item where a named voice of 0072's ends off its new name's entry under
m0025's rule (``roster_after``): the entry holding it before and after. Read only.
Usage: roster_cases.py DB_URL"""

import sys

from sqlalchemy import create_engine, text

from podcast_scraper.upgrade import reviewer_verdicts as rv
from podcast_scraper.upgrade.migrations import m0072_published_names_completed as m

mig = m.PublishedNamesCompletedMigration()
listed = m.load_list()
verdicts = rv.load(
    m.MIGRATION_ID, m.review_names(listed), m.VERDICTS_DIR, listed=listed, require_basis=True
)
with create_engine(sys.argv[1]).connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    counts = {k: 0 for k in m._COUNTS}
    pending = mig._pending(conn, m.applied_entries(listed, verdicts), counts)
    for item, voices in sorted(pending.items()):
        names = {v.voice: v.new for v in voices.values()}
        roles = {v.voice: v.new_role for v in voices.values() if v.new}
        nat, roster = conn.execute(
            text(
                "select natural_id, type_attrs->'speakers' from"
                " corpus.content_items where item_id=:i"
            ),
            {"i": item},
        ).one()
        roster = roster or []
        after = m.roster_after(roster, names, roles)
        for e in roster:
            if (
                isinstance(e, dict)
                and e.get("voices")
                and all(v in names and names[v] is None for v in e["voices"])
            ):
                print(f"{nat[:8]} entry dropped: {e.get('name')!r} voices {e['voices']}")
        for voice, name in names.items():
            if not name:
                continue
            now = next(
                (e for e in after if isinstance(e, dict) and voice in (e.get("voices") or [])), None
            )
            if now is not None and now.get("name") == name:
                continue
            print(f"{nat[:8]} {voice} -> {name!r}")
            print(
                "   before:",
                [(e.get("name"), e.get("voices")) for e in roster if isinstance(e, dict)],
            )
            print(
                "   after: ",
                [(e.get("name"), e.get("voices")) for e in after if isinstance(e, dict)],
            )
    conn.rollback()
