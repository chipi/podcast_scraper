"""Check the prediction's unmeasured claims: new-path status of the 54, and items with no reply."""

import json
import sys
from collections import Counter
from pathlib import Path

S = Path(sys.argv[1])
new = json.loads((S / "census_detail_new.json").read_text())
pred = json.loads((S / "predict_0068.json").read_text())
statuses = Counter(new[ep]["status"] for ep, _ in pred["in"])
print("new-path status of the 54:", dict(statuses))
old_all = json.loads((S / "census_old.json").read_text())
news = sum(1 for ep in old_all if ep.startswith("item:news_article:"))
print(f"items with a reply: {len(old_all)}; podcast {len(old_all) - news}; news {news}")
ids = ",\n".join("('" + ep.replace("'", "''") + "')" for ep, _ in pred["in"])
(S / "other_md5.sql").write_text(f"""BEGIN READ ONLY;
WITH w(natural_id) AS (VALUES
{ids}
)
SELECT count(*), md5(string_agg(i.item_id::text || ':' || i.type_attrs::text, '|' ORDER BY i.item_id))
FROM corpus.content_items i WHERE i.natural_id NOT IN (SELECT natural_id FROM w);
ROLLBACK;
""")
