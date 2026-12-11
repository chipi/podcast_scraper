"""Write rest_keys.sql: md5 of the 54 rows' type_attrs without the five summary keys, item_id order."""

import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
pred = json.loads((S / "predict_0068.json").read_text())
values = ",\n".join("('" + ep.replace("'", "''") + "')" for ep, _ in pred["in"])
(S / "rest_keys.sql").write_text(f"""BEGIN READ ONLY;
WITH w(natural_id) AS (VALUES
{values}
)
SELECT count(*), md5(string_agg(i.item_id::text || ':' ||
       (i.type_attrs - 'summary_title' - 'summary_bullets' - 'summary_short' - 'summary_text' - 'summary')::text,
       '|' ORDER BY i.item_id))
FROM corpus.content_items i JOIN w ON w.natural_id = i.natural_id;
ROLLBACK;
""")
