"""web_people.py <url> <out.json>: person_web's lookup set before step 3 (every GI person of a
served podcast episode, from the bridges' identities marked gi) against after (the one reader's
persons wants_web_lookup keeps), read-only over the clone's rows."""

import json
import sys
from pathlib import Path

from closelistening_common import served_rows
from closelistening_common.intelligence.entities.reader import read_entities, wants_web_lookup
from sqlalchemy import create_engine, text

engine = create_engine(sys.argv[1])


def _read(fn):
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        try:
            return fn(conn)
        finally:
            conn.rollback()


served_rows.on_rows = lambda: True
served_rows.read = _read

ents = read_entities(Path("/nonexistent"))
new = {e.id for e in ents.values() if e.kind == "person" and wants_web_lookup(e)}
with engine.connect() as conn:
    rows = conn.execute(
        text(
            "SELECT s.body FROM corpus.item_sidecars s JOIN corpus.content_items c USING (item_id)"
            " WHERE s.kind = 'bridge' AND c.content_type = 'podcast_episode' AND c.served > 0"
        )
    ).all()
old, names = set(), {}
for (body,) in rows:
    doc = body if isinstance(body, dict) else json.loads(body)
    for i in doc.get("identities") or []:
        if i.get("type") == "person" and (i.get("sources") or {}).get("gi"):
            old.add(i["id"])
            names[i["id"]] = i.get("display_name") or ""
lost = sorted(old - new)
lost_one_word = [i for i in lost if len(names.get(i, "").split()) == 1]
out = {
    "old": len(old),
    "new": len(new),
    "kept": len(old & new),
    "lost": len(lost),
    "lost_one_word": len(lost_one_word),
    "lost_multi_word": len(lost) - len(lost_one_word),
    "gained": len(new - old),
}
print(json.dumps(out, indent=1))
Path(sys.argv[2]).write_text(
    json.dumps({**out, "lost_ids": [(i, names.get(i)) for i in lost]}, indent=1)
)
