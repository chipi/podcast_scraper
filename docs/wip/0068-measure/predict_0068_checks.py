"""Check the prediction's unmeasured claims: new-path status of the 54, and items with no reply.

    predict_0068_checks.py [SCRATCH_DIR [OUT_DIR]]
Writes other_md5.sql and other_md5.ids.json; run it with
    psql ... -v ids="$(cat other_md5.ids.json)" -f other_md5.sql
"""

import json
import sys
from collections import Counter
from pathlib import Path

S = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else S
new = json.loads((S / "census_detail_new.json").read_text())
pred = json.loads((S / "predict_0068.json").read_text())
statuses = Counter(new[ep]["status"] for ep, _ in pred["in"])
print("new-path status of the 54:", dict(statuses))
old_all = json.loads((S / "census_old.json").read_text())
news = sum(1 for ep in old_all if ep.startswith("item:news_article:"))
print(f"items with a reply: {len(old_all)}; podcast {len(old_all) - news}; news {news}")
SQL = """BEGIN READ ONLY;
WITH w(natural_id) AS (SELECT jsonb_array_elements_text(:'ids'::jsonb))
SELECT count(*),
       md5(string_agg(i.item_id::text || ':' || i.type_attrs::text, '|' ORDER BY i.item_id))
FROM corpus.content_items i WHERE i.natural_id NOT IN (SELECT natural_id FROM w);
ROLLBACK;
"""
(OUT / "other_md5.sql").write_text(SQL)
(OUT / "other_md5.ids.json").write_text(json.dumps([ep for ep, _ in pred["in"]]))
