"""Write snapshot_rows.sql: export the census items' rows from m0068_snap as one JSON object.

snapshot_rows_sql.py [SCRATCH_DIR [OUT_DIR]]
psql ... -v ids="$(cat snapshot_rows.ids.json)" -f snapshot_rows.sql
"""

import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else S
ids = sorted(json.loads((S / "census_detail_old.json").read_text()))
SQL = """BEGIN READ ONLY;
WITH c(natural_id) AS (SELECT jsonb_array_elements_text(:'ids'::jsonb))
SELECT json_object_agg(i.natural_id, json_build_object('content_type', i.content_type,
                                                       'type_attrs', i.type_attrs))
FROM c JOIN corpus.content_items i ON i.natural_id = c.natural_id;
ROLLBACK;
"""
(OUT / "snapshot_rows.sql").write_text(SQL)
(OUT / "snapshot_rows.ids.json").write_text(json.dumps(ids))
print(f"ids: {len(ids)}")
