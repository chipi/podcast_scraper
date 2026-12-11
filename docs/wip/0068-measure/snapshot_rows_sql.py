"""Write snapshot_rows.sql: export the census items' rows from m0068_snap as one JSON object."""

import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
ids = sorted(json.loads((S / "census_detail_old.json").read_text()))
values = ",\n".join("('" + i.replace("'", "''") + "')" for i in ids)
sql = f"""BEGIN READ ONLY;
WITH c(natural_id) AS (VALUES
{values}
)
SELECT json_object_agg(i.natural_id, json_build_object('content_type', i.content_type,
                                                       'type_attrs', i.type_attrs))
FROM c JOIN corpus.content_items i ON i.natural_id = c.natural_id;
ROLLBACK;
"""
(S / "snapshot_rows.sql").write_text(sql)
print(f"ids: {len(ids)}")
