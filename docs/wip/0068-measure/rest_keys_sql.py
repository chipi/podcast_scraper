"""Write rest_keys.sql: md5 of the 54 rows' type_attrs without the five summary keys, item_id order.

rest_keys_sql.py [SCRATCH_DIR [OUT_DIR]]
psql ... -v ids="$(cat rest_keys.ids.json)" -f rest_keys.sql
"""

import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else S
pred = json.loads((S / "predict_0068.json").read_text())
SQL = """BEGIN READ ONLY;
WITH w(natural_id) AS (SELECT jsonb_array_elements_text(:'ids'::jsonb))
SELECT count(*), md5(string_agg(i.item_id::text || ':' ||
       (i.type_attrs - 'summary_title' - 'summary_bullets' - 'summary_short' - 'summary_text'
                    - 'summary')::text,
       '|' ORDER BY i.item_id))
FROM corpus.content_items i JOIN w ON w.natural_id = i.natural_id;
ROLLBACK;
"""
(OUT / "rest_keys.sql").write_text(SQL)
(OUT / "rest_keys.ids.json").write_text(json.dumps([ep for ep, _ in pred["in"]]))
