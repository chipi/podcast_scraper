"""lost90.py <url> <web_people.json>: for each multi-word person no longer looked up, what the
bridges say of it: sources (gi/kg) and in how many served podcast items."""

import json
import sys
from collections import Counter

from sqlalchemy import create_engine, text

engine = create_engine(sys.argv[1])
lost = [i for i, n in json.load(open(sys.argv[2]))["lost_ids"] if len((n or "").split()) > 1]
want = set(lost)
seen: dict = {}
with engine.connect() as conn:
    for (body,) in conn.execute(
        text(
            "SELECT s.body FROM corpus.item_sidecars s JOIN corpus.content_items c USING (item_id)"
            " WHERE s.kind = 'bridge' AND c.content_type = 'podcast_episode' AND c.served > 0"
        )
    ):
        doc = body if isinstance(body, dict) else json.loads(body)
        for i in doc.get("identities") or []:
            if i.get("id") in want:
                src = i.get("sources") or {}
                seen.setdefault(i["id"], Counter())[f"gi={src.get('gi')},kg={src.get('kg')}"] += 1
    in_entities = {
        r[0]
        for r in conn.execute(
            text("SELECT natural_id FROM corpus.entities WHERE natural_id = ANY(:ids)"),
            {"ids": lost},
        )
    }
shape = Counter(tuple(sorted(c)) for c in seen.values())
print("lost multi-word:", len(lost))
print("bridge source shapes:", dict(shape))
print("in corpus.entities:", len(in_entities))
for i in lost[:8]:
    print(i, dict(seen.get(i, {})))
