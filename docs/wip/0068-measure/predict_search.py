r"""0068's search docs: for the 26 podcast items, every summary doc's key, old and new text hash.

Writes search_before.sql, which reads the snapshot's embeddings rows for those keys plus global
counts, and search_docs.json (the expected hashes). The doc keys and the item ids go to the
SQL as data, in search_before.docs.json and search_before.items.json:

    predict_search.py [SCRATCH_DIR [OUT_DIR]]
    psql ... -v docs="$(cat search_before.docs.json)" -v items="$(cat search_before.items.json)" \
        -f search_before.sql
"""

import hashlib
import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else S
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
(OUT / "search_docs.json").write_text(json.dumps(docs, indent=1))
DOCS_SQL = """BEGIN READ ONLY;
WITH d AS (
  SELECT * FROM jsonb_to_recordset(:'docs'::jsonb)
    AS d(kind text, object_id text, old_hash text, new_hash text, changes boolean)
)
SELECT d.kind, d.changes,
       count(*) AS docs,
       count(e.object_id) AS with_row,
       count(*) FILTER (WHERE e.text_hash = d.old_hash) AS hash_old,
       count(*) FILTER (WHERE e.text_hash = d.new_hash) AS hash_new
FROM d LEFT JOIN corpus.embeddings e ON e.kind = d.kind AND e.object_id = d.object_id
GROUP BY d.kind, d.changes ORDER BY 1, 2;
WITH i(natural_id) AS (SELECT jsonb_array_elements_text(:'items'::jsonb))
SELECT 'fingerprint rows for the 26', count(*)
FROM corpus.index_fingerprints f JOIN i ON f.object_id = i.natural_id WHERE f.scope = 'item';
SELECT 'embeddings rows', count(*) FROM corpus.embeddings;
SELECT 'embeddings models', string_agg(DISTINCT model, ',') FROM corpus.embeddings;
SELECT 'search_chunks rows', count(*) FROM corpus.search_chunks;
SELECT 'served+title md5',
       md5(string_agg(item_id::text || ':' || served::text || ':' || title, '|' ORDER BY item_id))
FROM corpus.content_items;
ROLLBACK;
"""
(OUT / "search_before.sql").write_text(DOCS_SQL)
(OUT / "search_before.docs.json").write_text(
    json.dumps(
        [
            {
                "kind": d["kind"],
                "object_id": d["object_id"],
                "old_hash": d["old"],
                "new_hash": d["new"],
                "changes": d["changes"],
            }
            for d in docs
        ]
    )
)
(OUT / "search_before.items.json").write_text(
    json.dumps([ep for ep, ct in pred["in"] if ct == "podcast_episode"])
)
print(f"docs: {len(docs)}; changing: {sum(d['changes'] for d in docs)}")
