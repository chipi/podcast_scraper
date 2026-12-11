"""Write noreply.sql: items on the snapshot with and without a stored reply, by a join on natural_id."""

import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
ids = sorted(json.loads((S / "census_old.json").read_text()))
values = ",\n".join("('" + i.replace("'", "''") + "')" for i in ids)
(S / "noreply.sql").write_text(f"""BEGIN READ ONLY;
WITH r(natural_id) AS (VALUES
{values}
)
SELECT i.content_type, count(r.natural_id) AS with_reply, count(*) - count(r.natural_id) AS no_reply
FROM corpus.content_items i LEFT JOIN r ON r.natural_id = i.natural_id
GROUP BY i.content_type ORDER BY 1;
SELECT 'replies matching no row', count(*) FROM r WHERE natural_id NOT IN (SELECT natural_id FROM corpus.content_items);
ROLLBACK;
""")
print(f"ids: {len(ids)}")
