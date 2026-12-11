"""0068's search docs: for the 26 podcast items, every summary doc's key, old and new text hash.

Writes search_before.sql, which reads the snapshot's embeddings rows for those keys plus global
counts, and search_docs.json (the expected hashes).
"""

import hashlib
import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
old = json.loads((S / "census_detail_old.json").read_text())
new = json.loads((S / "census_detail_new.json").read_text())
pred = json.loads((S / "predict_0068.json").read_text())


def h(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


docs = []
for ep, ct in pred["in"]:
    if ct != "podcast_episode":
        continue
    ob, nb = old[ep]["bullets"], new[ep]["bullets"]
    for i, (a, b) in enumerate(zip(ob, nb)):
        docs.append(
            {
                "kind": "summary",
                "object_id": f"{ep}#b{i}",
                "item": ep,
                "old": h(a),
                "new": h(b),
                "changes": a != b,
            }
        )
    os_, ns_ = " ".join(ob[:2]), " ".join(nb[:2])
    docs.append(
        {
            "kind": "summary_short",
            "object_id": ep,
            "item": ep,
            "old": h(os_),
            "new": h(ns_),
            "changes": os_ != ns_,
        }
    )
(S / "search_docs.json").write_text(json.dumps(docs, indent=1))
vals = ",\n".join(
    "('{}', '{}', '{}', '{}', {})".format(
        d["kind"], d["object_id"].replace("'", "''"), d["old"], d["new"], str(d["changes"]).lower()
    )
    for d in docs
)
items = ",\n".join(
    "('" + ep.replace("'", "''") + "')" for ep, ct in pred["in"] if ct == "podcast_episode"
)
(S / "search_before.sql").write_text(f"""BEGIN READ ONLY;
WITH d(kind, object_id, old_hash, new_hash, changes) AS (VALUES
{vals}
)
SELECT d.kind, d.changes,
       count(*) AS docs,
       count(e.object_id) AS with_row,
       count(*) FILTER (WHERE e.text_hash = d.old_hash) AS hash_old,
       count(*) FILTER (WHERE e.text_hash = d.new_hash) AS hash_new
FROM d LEFT JOIN corpus.embeddings e ON e.kind = d.kind AND e.object_id = d.object_id
GROUP BY d.kind, d.changes ORDER BY 1, 2;
WITH i(natural_id) AS (VALUES
{items}
)
SELECT 'fingerprint rows for the 26', count(*) FROM corpus.index_fingerprints f JOIN i ON f.object_id = i.natural_id WHERE f.scope = 'item';
SELECT 'embeddings rows', count(*) FROM corpus.embeddings;
SELECT 'embeddings models', string_agg(DISTINCT model, ',') FROM corpus.embeddings;
SELECT 'search_chunks rows', count(*) FROM corpus.search_chunks;
SELECT 'served+title md5', md5(string_agg(item_id::text || ':' || served::text || ':' || title, '|' ORDER BY item_id)) FROM corpus.content_items;
ROLLBACK;
""")
print(f"docs: {len(docs)}; changing: {sum(d['changes'] for d in docs)}")
