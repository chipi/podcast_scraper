"""Write the54_md5.sql, raw11.sql and new_hash_check.sql (static) and their value files.

measure_sql.py [SCRATCH_DIR [OUT_DIR]]
psql ... -v ids="$(cat the54_md5.ids.json)" -f the54_md5.sql
psql ... -v ids="$(cat raw11.ids.json)" -f raw11.sql
psql ... -v docs="$(cat new_hash_check.docs.json)" -f new_hash_check.sql
"""

import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else S
pred = json.loads((S / "predict_0068.json").read_text())
docs = json.loads((S / "search_docs.json").read_text())

THE54_SQL = """WITH w(natural_id) AS (SELECT jsonb_array_elements_text(:'ids'::jsonb))
SELECT md5(string_agg(i.item_id::text || ':' || i.type_attrs::text, '|' ORDER BY i.item_id))
FROM corpus.content_items i JOIN w ON w.natural_id = i.natural_id;
"""
RAW11_SQL = """WITH w(natural_id) AS (SELECT jsonb_array_elements_text(:'ids'::jsonb))
SELECT count(*) FROM corpus.content_items i JOIN w ON w.natural_id = i.natural_id
WHERE ltrim(i.type_attrs->>'summary') LIKE '{%';
"""
NEW_HASH_SQL = """WITH d AS (
  SELECT * FROM jsonb_to_recordset(:'docs'::jsonb)
    AS d(kind text, natural_id text, idx int, new_hash text)
)
SELECT count(*) FILTER (WHERE encode(sha256(convert_to(
         CASE WHEN d.kind = 'summary' THEN i.type_attrs->'summary_bullets'->>d.idx
              ELSE i.type_attrs->>'summary_short' END, 'UTF8')), 'hex') = d.new_hash)
       || ' of ' || count(*)
FROM d JOIN corpus.content_items i ON i.natural_id = d.natural_id;
"""

the54 = [ep for ep, _ in pred["in"]]
(OUT / "the54_md5.sql").write_text(THE54_SQL)
(OUT / "the54_md5.ids.json").write_text(json.dumps(the54))
raw11 = json.loads((S / "raw_rows_equal.json").read_text()) + [
    "item:news_article:00d1f2e9bc809acf5907"
]
(OUT / "raw11.sql").write_text(RAW11_SQL)
(OUT / "raw11.ids.json").write_text(json.dumps(raw11))
# The doc text the nightly will embed, from the applied rows: bullet i, and summary_short.
changing = [d for d in docs if d["changes"]]
rows = [
    {
        "kind": d["kind"],
        "natural_id": d["item"],
        "idx": int(d["object_id"].rsplit("#b", 1)[1]) if d["kind"] == "summary" else -1,
        "new_hash": d["new"],
    }
    for d in changing
]
(OUT / "new_hash_check.sql").write_text(NEW_HASH_SQL)
(OUT / "new_hash_check.docs.json").write_text(json.dumps(rows))
print(f"the54: {len(the54)}; raw11: {len(raw11)}; changing docs: {len(changing)}")
