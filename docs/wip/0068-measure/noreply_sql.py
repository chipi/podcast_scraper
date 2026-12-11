r"""Write noreply.sql: the snapshot items with and without a stored reply, joined on natural_id.

    noreply_sql.py [SCRATCH_DIR [OUT_DIR]]
    psql ... -c '\set ids `cat noreply.ids.json`' -f noreply.sql

The ids file (150 KB) is over the 128 KB limit on one argv string, so -v ids="$(cat ...)" fails;
psql reads the file itself through the backtick, and the SQL still gets it as a variable.
"""

import json
import sys
from pathlib import Path

S = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else S
ids = sorted(json.loads((S / "census_old.json").read_text()))
SQL = """BEGIN READ ONLY;
WITH r(natural_id) AS (SELECT jsonb_array_elements_text(:'ids'::jsonb))
SELECT i.content_type, count(r.natural_id) AS with_reply, count(*) - count(r.natural_id) AS no_reply
FROM corpus.content_items i LEFT JOIN r ON r.natural_id = i.natural_id
GROUP BY i.content_type ORDER BY 1;
WITH r(natural_id) AS (SELECT jsonb_array_elements_text(:'ids'::jsonb))
SELECT 'replies matching no row', count(*) FROM r
WHERE natural_id NOT IN (SELECT natural_id FROM corpus.content_items);
ROLLBACK;
"""
(OUT / "noreply.sql").write_text(SQL)
(OUT / "noreply.ids.json").write_text(json.dumps(ids))
print(f"ids: {len(ids)}")
