import json
import os
import sys

import sqlalchemy as sa

path = sys.argv[1]
m = json.load(open(path))
src = m["sources"]
e = sa.create_engine(os.environ["GATE_COPY_URL"])  # the gate copy, read only
with e.connect() as c:
    c.execute(sa.text("SET TRANSACTION READ ONLY"))
    db = {
        r[0]: r[1]
        for r in c.execute(
            sa.text(
                "select natural_id, type_attrs->>'feed_rss_url' from corpus.sources "
                "where natural_id like 'podcast:%'"
            )
        )
    }
new, bad = {}, []
for k, v in src.items():
    nid = "podcast:" + k.replace(":", "", 1)
    if db.get(nid) != v.get("url"):
        bad.append((k, nid, db.get(nid), v.get("url")))
    new[nid] = v
print(
    "manifest",
    len(src),
    "db podcast sources",
    len(db),
    "mapped",
    len(new),
    "url mismatches",
    len(bad),
    "db not in manifest",
    len(set(db) - set(new)),
)
for b in bad[:5]:
    print(b)
if not bad and set(db) == set(new):
    m["sources"] = new
    m["rekeyed"] = (
        "feed_id sha256:<hex> -> natural_id podcast:sha256<hex>; each url equal to "
        "the source row's feed_rss_url (80 of 80)"
    )
    json.dump(m, open(path + ".new", "w"), indent=2, sort_keys=True)
    os.replace(path + ".new", path)
    print("rekeyed")
